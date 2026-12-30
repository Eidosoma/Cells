// Contact shade above Standard: the same shade as core/settled/contact.js works out (ground-truth ambient occlusion: the same formula, steps,
// reach and strength), for a fraction of what the graphics card did for it (30 December 2026).
//
// Two things made it dear where the camera stands near, as on a bench: every one of the picture's pixels looked at 48 places round it and
// was then smoothed over 24 more; and where the shade reaches far on the screen, those places lie so far apart that the card finds
// few of them in its texture memory (measured: 4.5 ms with a reach of 92 pixels, 1.9 with the same reads of a small picture). So here
//
//   sizes    the solid parts' depth is put once more into one picture, at a quarter, an eighth and a sixteenth of its size side by side, and
//            a place far off is read from a small one, a near one from the whole. Each of its texels is the depth of one true
//            point, never a mean, which would be a surface that is not there (M. McGuire, M. Mara and D. Luebke, "Scalable Ambient
//            Obscurance", High Performance Graphics 2012);
//   shade    is worked out for as many points as Standard has, not for each pixel of a finer picture. Four neighbours, two by two, look in
//            four ways between them;
//   smooth   takes the mean of the points round each, on its own surface, the outermost by half: each of the four ways then counts the same, and
//            what differs by the way each looked is gone, not only less. ROUND says how far: two points each way, for with
//            one the picture was sharper by nothing one could see, and soft blots came and went in narrow folds while it moved;
//   lay      gives each pixel of the solid parts' picture the shade of the points round it that lie on its own surface, by depth and by facing: of
//            the four nearest, and at a rim of the sixteen nearest. Where that picture is as fine as the page's own canvas, this is done
//            while the shade is laid over it. Where it is coarser (High on a screen of two pixels for one, a very large window) it is
//            done in a picture of its own, and that is stretched over the canvas, softly, as Standard's is: laid on at once, each rim
//            had steps, and light specks where a pixel took the shade of the wrong side.
//
// Standard keeps core/settled/contact.js, to the pixel. Where the browser cannot draw into a picture of whole numbers' precision
// (`FineShade.can`), so does every level.

import * as THREE from "../three.js";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";
import { shadersOf } from "./making.js";

/** A point is given the mean of those up to ROUND from it, each way. A pixel is content with so much of its own surface in the four points nearest to it (ENOUGH). */
const ENOUGH = 0.5, ROUND = 2;
/** How many smaller sizes of the depth there are, the first being 1 / 2 ** FIRST; and how many of a size's own texels off a place is at least that is read from it (the paper's q': 8 to 32 are alike). */
const SIZES = 3, FIRST = 2, NEAR = 8;

const QUAD = /* glsl */ `void main() { gl_Position = vec4(position.xy, 1.0, 1.0); }`; // as far away as can be

/** Shared by all four: where a pixel of the solids' picture lies in the scene, as the camera sees it, and how a facing is written into two numbers and read again. */
const HEAD = /* glsl */ `
precision highp int;
uniform highp sampler2D tDepth;
uniform vec2 uRoom;   // the camera's near and far
uniform vec4 uSlope;  // from a place in the solids' picture, in its pixels, to the way across and up for each unit of depth: times xy, plus zw
uniform ivec2 uWhole; // the solids' picture's size
uniform vec2 uStep;   // how many of its pixels stand for one point of the shade, each way
/** How far from the camera's plane a depth lies: 0 to 1 as the card keeps it, to the scene's units. */
float awayOf(float depth) { return uRoom.x * uRoom.y / (uRoom.y - (uRoom.y - uRoom.x) * depth); }
vec3 placeOf(vec2 at, float away) { return vec3((at * uSlope.xy + uSlope.zw) * away, -away); }
/** The pixel of the solids' picture that a point of the shade stands for. */
ivec2 pixelOf(ivec2 point) { return min(ivec2((vec2(point) + 0.5) * uStep), uWhole - 1); }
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

/** Which points are taken for one surface: both the smoothing's and the laying's. How like the facing, and how near the one lies to the other's plane (settled/contact.js, denoiseSample). */
const LIKE = /* glsl */ `
/** A point of the shade as it is kept: how open, how far off in units of the reach (its numbers are of half precision), and its facing in two. Where nothing stands: below nought. */
const vec4 NOTHING = vec4(1.0, -1.0, 0.0, 0.0);
float likeness(vec3 place, vec3 facing, vec3 other, vec3 otherFacing) {
  float alike = max(dot(facing, otherFacing), 0.0);
  return alike * alike * alike * max(1.0 - abs(dot(place - other, facing)) / (2.0 * uReach), 0.0);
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

/** How open the scene is round a point, 0 to 1: settled/contact.js's own formula and steps, along three lines, `turn` (0 to 1) of the way from each to the next. */
const OPEN = /* glsl */ `
#include <common>
#include <packing>
uniform highp sampler2D tNormal;
uniform highp sampler2D tSizes;
uniform ivec4 uSizes[SIZES]; // where each smaller size stands in their picture, and how large it is
uniform vec2 uPixels; // how many pixels of the solids' picture one of the scene's units is across, one unit from the camera
uniform float uReach;
uniform float uPower;
/** What stands at a place of the solids' picture (at, in its pixels), read from the size that suits how far off it is: 0 is the whole, and else its texels are 2 ** size pixels wide. */
vec3 standsAt(vec2 at, int size) {
  vec2 held = clamp(at, vec2(0.0), vec2(uWhole) - 0.5);
  if (size == 0) return placeOf(at, awayOf(texelFetch(tDepth, ivec2(held), 0).x));
  ivec4 box = uSizes[size - FIRST];
  ivec2 texel = min(ivec2(held) >> size, box.zw - 1);
  return placeOf(vec2((texel << size) + (1 << (size - 1))) + 0.5 + at - held, texelFetch(tSizes, box.xy + texel, 0).x);
}
float openAt(vec2 at, vec3 place, vec3 facing, float turn) {
  vec3 viewDir = normalize(-place);
  float open = 0.0;
  for (int i = 0; i < 3; i++) {
    float angle = (float(i) + turn) * PI / 3.0;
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
  return pow(clamp(open / 3.0, 0.0, 1.0), uPower);
}
/** Four neighbours, two by two, look in ways of their own, evenly spread between two of the lines. */
float turnOf(ivec2 point) { return (float(((point.x ^ point.y) & 1) * 2 + (point.y & 1)) + 0.5) / 4.0; }
`;

const shade = {
  fragmentShader: /* glsl */ `${HEAD}${OPEN}${LIKE}
void main() {
  ivec2 point = ivec2(gl_FragCoord.xy), pixel = pixelOf(point);
  float depth = texelFetch(tDepth, pixel, 0).x;
  if (depth >= 1.0) { gl_FragColor = NOTHING; return; }
  float away = awayOf(depth);
  vec2 at = vec2(pixel) + 0.5;
  vec3 facing = unpackRGBToNormal(texelFetch(tNormal, pixel, 0).rgb);
  gl_FragColor = vec4(openAt(at, placeOf(at, away), facing, turnOf(point)), away / uReach, folded(facing));
}`,
};

const smooth = {
  fragmentShader: /* glsl */ `${HEAD}
uniform float uReach;${LIKE}
uniform highp sampler2D tShade;
uniform ivec2 uPoints; // the shade's own size
void main() {
  ivec2 point = ivec2(gl_FragCoord.xy);
  vec4 own = texelFetch(tShade, point, 0);
  gl_FragColor = own;
  if (own.y < 0.0) return;
  vec3 facing = unfolded(own.zw), place = placeOf(vec2(pixelOf(point)) + 0.5, own.y * uReach);
  float sum = own.x, weight = 1.0;
  for (int y = -ROUND; y <= ROUND; y++) for (int x = -ROUND; x <= ROUND; x++) {
    if (x == 0 && y == 0) continue;
    ivec2 there = clamp(point + ivec2(x, y), ivec2(0), uPoints - 1);
    vec4 other = texelFetch(tShade, there, 0);
    if (other.y < 0.0) continue;
    float w = (abs(x) < ROUND ? 1.0 : 0.5) * (abs(y) < ROUND ? 1.0 : 0.5) * likeness(place, facing, placeOf(vec2(pixelOf(there)) + 0.5, other.y * uReach), unfolded(other.zw));
    sum += w * other.x;
    weight += w;
  }
  gl_FragColor.x = sum / weight;
}`,
};

const lay = {
  fragmentShader: /* glsl */ `${HEAD}
#include <packing>
uniform highp sampler2D tNormal;
uniform float uReach;${LIKE}
uniform highp sampler2D tShade;
uniform ivec2 uPoints;
uniform vec2 uPicture; // the size of the picture it is laid over
uniform float uStrength;
/** The shade of a point, and how far it lies on the same surface: never quite nothing, and then the more the nearer it is in depth, for a pixel none of whose neighbours lies on its own (a thin leg, what shows between two balls). */
vec2 sharedWith(vec3 place, vec3 facing, ivec2 point) {
  ivec2 there = clamp(point, ivec2(0), uPoints - 1);
  vec4 other = texelFetch(tShade, there, 0);
  if (other.y < 0.0) return vec2(1.0, 0.000001);
  float away = other.y * uReach;
  return vec2(other.x, likeness(place, facing, placeOf(vec2(pixelOf(there)) + 0.5, away), unfolded(other.zw)) + 0.001 * uReach / (uReach + abs(place.z + away)));
}
void main() {
  vec2 at = gl_FragCoord.xy / uPicture * vec2(uWhole);
  ivec2 pixel = min(ivec2(at), uWhole - 1);
  float depth = texelFetch(tDepth, pixel, 0).x;
  if (depth >= 1.0) { gl_FragColor = vec4(1.0); return; }
  float away = awayOf(depth);
  vec3 place = placeOf(vec2(pixel) + 0.5, away), facing = unpackRGBToNormal(texelFetch(tNormal, pixel, 0).rgb);
  vec2 among = (at - floor(0.5 * uStep) - 0.5) / uStep, part = fract(among);
  ivec2 first = ivec2(floor(among));
  float sum = 0.0, weight = 0.0;
  for (int k = 0; k < 4; k++) {
    ivec2 side = ivec2(k & 1, k >> 1);
    vec2 other = sharedWith(place, facing, first + side);
    float w = (side.x == 1 ? part.x : 1.0 - part.x) * (side.y == 1 ? part.y : 1.0 - part.y) * other.y;
    sum += w * other.x;
    weight += w;
  }
  // At a rim the four nearest points may lie on other surfaces: then the twelve round them are asked too, and count for what is wanting.
  if (weight < ENOUGH) {
    float more = 0.0, by = 0.0;
    for (int y = -1; y <= 2; y++) for (int x = -1; x <= 2; x++) {
      if ((x == 0 || x == 1) && (y == 0 || y == 1)) continue;
      vec2 other = sharedWith(place, facing, first + ivec2(x, y));
      more += other.x * other.y;
      by += other.y;
    }
    sum += (ENOUGH - weight) * more / by;
    weight = ENOUGH;
  }
  gl_FragColor = vec4(vec3(mix(1.0, sum / weight, uStrength)), 1.0);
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
    this.points = own(THREE.HalfFloatType, THREE.RGBAFormat);
    this.smoothed = own(THREE.HalfFloatType, THREE.RGBAFormat);
    this.laid = own(THREE.HalfFloatType, THREE.RedFormat); // of the solids' picture's size, once it is needed
    this.laid.texture.minFilter = this.laid.texture.magFilter = THREE.LinearFilter;
    const value = (given) => ({ value: given });
    this.uniforms = {
      tDepth: value(solids.depthTexture), tNormal: value(solids.texture), tSizes: value(this.sizes.texture), tShade: value(this.points.texture), tLaid: value(this.laid.texture),
      uRoom: value(new THREE.Vector2()), uSlope: value(new THREE.Vector4()), uWhole: value(new THREE.Vector2()), uStep: value(new THREE.Vector2(1, 1)), uPoints: value(new THREE.Vector2()), uPicture: value(new THREE.Vector2()),
      uPixels: value(new THREE.Vector2()), uSizes: value(new Int32Array(4 * SIZES)), uReach: value(1), uPower: value(1), uStrength: value(1),
    };
    this.surface = ({ fragmentShader }, steps = 1, more = {}) => {
      const made = new THREE.ShaderMaterial({ defines: { SIZES, FIRST, ROUND, STEPS: steps, NEAR_TEXELS: NEAR.toFixed(1), ENOUGH: ENOUGH.toFixed(3) }, vertexShader: QUAD, fragmentShader, blending: THREE.NoBlending, depthTest: false, depthWrite: false, toneMapped: false, ...more });
      made.uniforms = this.uniforms; // one set for all of them
      return made;
    };
    this.sizing = this.surface(sizes);
    this.smoothing = this.surface(smooth);
    this.bySteps = new Map(); // what works the shade out, for each number of steps asked for: its shader is kept with it
    this.shading = null; // the one now used
    this.apart = false; // whether the shade was laid on in a picture of its own
    // Laid on, it is the picture times the shade, its cover kept.
    const { DstColorFactor, ZeroFactor, DstAlphaFactor, AddEquation, CustomBlending } = THREE;
    const over = { transparent: true, blending: CustomBlending, blendSrc: DstColorFactor, blendDst: ZeroFactor, blendEquation: AddEquation, blendSrcAlpha: DstAlphaFactor, blendDstAlpha: ZeroFactor, blendEquationAlpha: AddEquation };
    this.laying = this.surface(lay, 1, { depthFunc: THREE.GreaterDepth, ...over });
    this.layingApart = this.surface(lay);
    this.stretching = this.surface(stretch, 1, over);
    this.quad = new FullScreenQuad(null);
  }

  /** `width`, `height`: the solids' picture's; `part`: how many of its pixels one point of the shade stands for, each way (1 to 2). */
  setSize(width, height, part) {
    const u = this.uniforms, points = [Math.max(1, Math.ceil(width / part)), Math.max(1, Math.ceil(height / part))];
    u.uWhole.value.set(width, height);
    u.uPoints.value.set(...points);
    u.uStep.value.set(width / points[0], height / points[1]);
    this.points.setSize(...points);
    this.smoothed.setSize(...points);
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

  /** What follows the camera and the view's scale, and how many steps each point takes. */
  set(camera, { reach, power, samples }) {
    const u = this.uniforms, p = camera.projectionMatrix.elements, { x: width, y: height } = u.uWhole.value;
    u.uRoom.value.set(camera.near, camera.far);
    // From pixels to -1 to 1 across the picture, and from there to the way the camera looks: its middle may lie to one side (a view offset).
    u.uSlope.value.set(2 / (width * p[0]), 2 / (height * p[5]), (p[8] - 1) / p[0], (p[9] - 1) / p[5]);
    u.uPixels.value.set((p[0] * width) / 2, (p[5] * height) / 2);
    u.uReach.value = reach;
    u.uPower.value = power;
    this.shading = this.forSamples(samples);
  }

  /** What works the shade out for so many samples: a point takes as many steps along each of its three lines, both ways, as settled/contact.js does. */
  forSamples(samples) {
    const steps = Math.floor((samples + 2) / 3);
    if (!this.bySteps.has(steps)) this.bySteps.set(steps, this.surface(shade, steps));
    return this.bySteps.get(steps);
  }

  /** The pieces that make its shaders ready for so many samples (core/making.js). */
  *making(renderer, samples, how) {
    for (const [surface, target] of [[this.sizing, this.sizes], [this.forSamples(samples), this.points], [this.smoothing, this.smoothed], [this.laying, null], [this.layingApart, this.laid], [this.stretching, null]]) {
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
    this.draw(renderer, this.shading, this.points);
    u.tShade.value = this.points.texture;
    this.draw(renderer, this.smoothing, this.smoothed);
    u.tShade.value = this.smoothed.texture;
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
    for (const thing of [this.sizes, this.points, this.smoothed, this.laid, this.sizing, this.smoothing, this.laying, this.layingApart, this.stretching, this.quad, ...this.bySteps.values()]) thing.dispose();
  }
}
