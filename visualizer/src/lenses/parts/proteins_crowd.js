// Tens of thousands of proteins drawn as one thing (parts/proteins_many.js says who stands where): what the page asks of them, which
// colour each wears, how they step back, and which one the pointer meets. It takes the place of the meshes that cell_dress.js
// (ProteinsPart) makes of a few thousand, on a part of that kind, so that the page asks both the same things.
//
// Each is a ball of its protein's own volume, and one triangle: large enough to hide the ball, turned to the eye, with the ball itself worked
// out for each pixel (where the eye's ray meets it, which way it faces there, how deep it lies), so that it is round at every distance and
// every graphics level and costs a level nothing more. It has a light of its own: from the side the page's lamp stands on, and dimmer the
// deeper in the slab a ball stands, for the eye to tell the upper ones. So it takes no part in the look above Standard (cell_levels.js leaves
// alone what has its own shader), casts no shadow and takes none, and its colour is the key's under every light.

import * as THREE from "../../three.js";
import { jobTokens } from "./proteins.js";

// What a press on one chooses, by its side: the cell's inside, or else the membrane, whose envelope holds all that stands beyond it. (The page names only what can be chosen.)
const INSIDE = new Set(["inside", "not known"]);

/** The colour a token of the page's palette (src/page.css) has now. */
const toned = (palette, token) => new THREE.Color(palette[token.replace(/-(.)/g, (_, letter) => letter.toUpperCase())]);

/** The nearest ball that a ray meets: `at` holds x, y, z and radius of each. Its number, or -1; `out` takes how far along the ray. */
export function firstMet(at, count, origin, way, out) {
  const { x: ox, y: oy, z: oz } = origin, { x: wx, y: wy, z: wz } = way;
  let best = Infinity, found = -1;
  for (let index = 0, o = 0; index < count; index++, o += 4) {
    const x = at[o] - ox, y = at[o + 1] - oy, z = at[o + 2] - oz, along = x * wx + y * wy + z * wz;
    const off = x * x + y * y + z * z - along * along, square = at[o + 3] * at[o + 3];
    if (off > square) continue;
    const far = along - Math.sqrt(square - off);
    if (far > 0 && far < best) (best = far), (found = index);
  }
  out.far = best;
  return found;
}

/** How long the balls take to grow to their size in a picture that stood before them, in milliseconds. */
const GROW_MS = 450;

const MOST = 8; // colours: the five jobs' and the pale one of the rest (`jobTokens`), with room
const VERTEX = /* glsl */ `
attribute vec4 ball; attribute float tone;
uniform vec3 uTones[${MOST}]; uniform float uPixel; uniform float uGrown; uniform vec2 uSlab;
flat varying vec4 vBall; flat varying vec3 vTone; varying vec3 vAt;
void main() {
  vec3 middle = (modelViewMatrix * vec4(ball.xyz, 1.0)).xyz;
  float radius = ball.w * uGrown * length(modelViewMatrix[0].xyz), far = length(middle);
  vBall = vec4(middle, radius);
  vTone = uTones[int(tone + 0.5)] * mix(DEEP, 1.0, smoothstep(uSlab.x, uSlab.y, ball.y + ball.w));
  if (far <= radius * 1.01) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; } // the eye is in it: not drawn
  vec3 way = middle / far, across = normalize(cross(way, abs(way.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
  // The ball's outline as the eye sees it, on the plane through its middle, and a pixel more for its soft edge.
  float reach = radius * far / sqrt(far * far - radius * radius) + far * uPixel;
  vAt = middle + (across * position.x + cross(across, way) * position.y) * reach;
  gl_Position = projectionMatrix * vec4(vAt, 1.0);
}`;
const FRAGMENT = /* glsl */ `
uniform mat4 projectionMatrix; uniform vec3 uSun; uniform float opacity; uniform float uFirm;
flat varying vec4 vBall; flat varying vec3 vTone; varying vec3 vAt;
void main() {
  vec3 way = normalize(vAt), middle = vBall.xyz;
  float along = dot(way, middle), off = length(middle - along * way), radius = vBall.w;
  float cover = clamp((radius - off) / max(fwidth(off), 1e-9) + 0.5, 0.0, 1.0);
  if (cover <= 0.0) discard;
  vec3 met = way * (along - sqrt(max(radius * radius - off * off, 0.0))), facing = normalize(met - middle);
  vec4 clip = projectionMatrix * vec4(met, 1.0);
  gl_FragDepth = 0.5 * clip.z / clip.w + 0.5;
  float day = 0.5 + 0.5 * dot(facing, uSun);
  gl_FragColor = vec4(vTone * mix(SHADE, SUNNY, day * day), mix(cover * opacity, 1.0, uFirm));
  #include <colorspace_fragment>
}`;
/** How bright a ball is on the side turned from the light and on the one turned to it, and how much the deepest in the slab keeps of that: chosen so that a job's proteins are, all in all, the key's colour (tests/cell_small_scale.test.mjs). */
export const LIGHT = { shade: 0.56, sunny: 1.3, deep: 0.76 };

/**
 * The surface of the balls. Whole, its edges are smoothed by the screen's own samples, as every other edge is: how many of a pixel's samples a
 * ball takes is told by its alpha, which then stands in them, and the page would shine through a rim half as solid as the ball. So they are drawn
 * a second time (`firm`), where they stand already and nowhere else, to make what they took solid. Stepped back, a ball is laid over what lies
 * behind it, the nearest alone, and drawn once.
 */
function ballsOf(slab) {
  const said = (value) => value.toFixed(3);
  const material = new THREE.ShaderMaterial({
    vertexShader: VERTEX, fragmentShader: FRAGMENT, defines: { SHADE: said(LIGHT.shade), SUNNY: said(LIGHT.sunny), DEEP: said(LIGHT.deep) },
    uniforms: { uTones: { value: Array.from({ length: MOST }, () => new THREE.Color(1, 1, 1)) }, uSun: { value: new THREE.Vector3(0, 1, 0) }, uPixel: { value: 0.001 }, uGrown: { value: 1 }, uSlab: { value: new THREE.Vector2(...slab) }, opacity: { value: 1 }, uFirm: { value: 0 } },
    blending: THREE.CustomBlending, blendEquationAlpha: THREE.MaxEquation, blendSrc: THREE.OneFactor, blendDst: THREE.ZeroFactor, alphaToCoverage: true,
  });
  material.userData.noContact = true;
  const firm = new THREE.ShaderMaterial({
    vertexShader: VERTEX, fragmentShader: FRAGMENT, defines: material.defines, uniforms: { ...material.uniforms, uFirm: { value: 1 } }, alphaToCoverage: true, // one program for both, which the first picture waits for: as solid as can be it takes every sample
    depthFunc: THREE.EqualDepth, depthWrite: false,
    blending: THREE.CustomBlending, blendSrc: THREE.ZeroFactor, blendDst: THREE.OneFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneFactor,
  });
  firm.userData.noContact = true;
  return { balls: material, firm };
}

/**
 * The part (ctx.proteins) that wears the slab's proteins: one mesh, a triangle and a colour for each. All of it is there at once but the proteins themselves,
 * so that it takes the page's colours and steps back as it will with them; `part.fill` puts them in (`made`, proteinsInMany), in pieces, and until then it is not seen or met.
 */
export function crowdOn(part, kinds, { cut, slab }) {
  const job = kinds.columns.indexOf("job"), side = kinds.columns.indexOf("side"), tokens = jobTokens(kinds), names = [...new Set(tokens.values())];
  let at = null, kind = null, machine = null, machines = null, tones = null, count = 0;
  const geometry = new THREE.InstancedBufferGeometry(), { balls, firm } = ballsOf([cut - slab, cut]), mesh = new THREE.Mesh(geometry, balls), again = new THREE.Mesh(geometry, firm);
  geometry.setAttribute("position", new THREE.Float32BufferAttribute([-Math.sqrt(3), -1, 0, Math.sqrt(3), -1, 0, 0, 2, 0], 3)); // a triangle round the circle of radius 1
  geometry.instanceCount = 0;
  mesh.frustumCulled = again.frustumCulled = false; // its three corners say nothing of where the balls are
  again.renderOrder = 1; // after all that is solid
  again.raycast = () => {};
  const { uniforms } = balls, size = new THREE.Vector2();
  mesh.onBeforeRender = again.onBeforeRender = (renderer, scene, camera, _, material) => {
    const sun = part.lens?.stage?.sun;
    if (sun) uniforms.uSun.value.copy(sun.position).sub(sun.target.position).transformDirection(camera.matrixWorldInverse);
    uniforms.uPixel.value = 2 / (camera.projectionMatrix.elements[5] * renderer.getDrawingBufferSize(size).y);
    uniforms.opacity.value = balls.opacity;
    material.uniformsNeedUpdate = true;
  };
  // What is under the pointer, as the page's words ask for it (protein_words.js): only the one that was met.
  mesh.userData.marks = [];
  mesh.userData.met = null;
  const inverse = new THREE.Matrix4(), ray = new THREE.Ray(), out = {};
  mesh.raycast = (raycaster, hits) => {
    if (!mesh.visible) return;
    inverse.copy(mesh.matrixWorld).invert();
    ray.copy(raycaster.ray).applyMatrix4(inverse);
    const met = firstMet(at, count, ray.origin, ray.direction, out);
    mesh.userData.met = null;
    if (met < 0) return;
    const point = ray.at(out.far, new THREE.Vector3()).applyMatrix4(mesh.matrixWorld), distance = point.distanceTo(raycaster.ray.origin);
    if (distance < raycaster.near || distance > raycaster.far) return;
    if (mesh.userData.marks[0]?.index !== met) {
      const row = kinds.rows[kind[met]];
      mesh.userData.marks[0] = { index: met, kind: row, token: names[tones[met]], held: !INSIDE.has(row[side]), machine: machines[machine[met] - 1] ?? null, position: new THREE.Vector3().fromArray(at, 4 * met), radius: at[4 * met + 3] };
    }
    mesh.userData.met = 0;
    hits.push({ distance, point, object: mesh, instanceId: met });
  };
  const own = Object.getPrototypeOf(part);
  part.colour = function (palette) {
    const { meshes } = this;
    this.meshes = []; // its own colours, laid on here
    own.colour.call(this, palette);
    this.meshes = meshes;
    // One grey for all where colour says something else than their jobs: the one the smaller crowds have (cell_dress.js).
    uniforms.uTones.value.forEach((tone, index) => tone.copy(this.jobs && names[index] ? toned(palette, names[index]) : this.worn.color));
  };
  part.look = function (fade, dim, hot) {
    own.look.call(this, fade, dim, hot);
    const whole = !balls.transparent;
    balls.depthWrite = true; // stepped back too: else all that stand behind one another would add up
    balls.alphaToCoverage = whole;
    again.visible = whole && mesh.visible;
    [balls.blendSrc, balls.blendDst] = whole ? [THREE.OneFactor, THREE.ZeroFactor] : [THREE.SrcAlphaFactor, THREE.OneMinusSrcAlphaFactor];
  };
  part.register(balls, { base: 1, full: 1, hue: null, shade: 0, emissive: 0, sketch: false });
  balls.toneMapped = again.material.toneMapped = false; // on both, or they are two programs
  part.meshes = [mesh];
  part.add(mesh, again);
  mesh.visible = again.visible = false;
  part.fill = function* (made) {
    ({ at, kind, machine, machines, count } = made);
    const tokenOf = Uint8Array.from(kinds.rows, (row) => names.indexOf(tokens.get(row[job])));
    tones = Uint8Array.from(kind, (row) => tokenOf[row]);
    yield;
    geometry.setAttribute("ball", new THREE.InstancedBufferAttribute(at, 4));
    geometry.setAttribute("tone", new THREE.InstancedBufferAttribute(tones, 1));
    geometry.instanceCount = count;
  };
  // Into a picture that stands without them they come each in its place, from nothing to its size, slowly at first and at last: solid all the while, so that what they hide goes behind them little by little.
  // However long a frame took, no step is more than a sixth of the way. At once with `still`. Returns whether they still grow.
  let share = 0, last = null;
  part.grow = (still) => {
    const now = performance.now();
    share = still ? 1 : Math.min(1, share + Math.min(1 / 6, (now - (last ?? now)) / GROW_MS));
    last = now;
    uniforms.uGrown.value = share * share * (3 - 2 * share);
    mesh.visible = share > 0;
    again.visible = mesh.visible && !balls.transparent;
    return share < 1;
  };
  return part;
}
