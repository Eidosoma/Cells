// The field of cells: what is seen on the way between an organ and the sheet of cells in a living cell's view, where else nothing but the sheet's ring is drawn. A layer of cells like the sheet's, at
// their true size, goes on round the sheet, in its plane and farther off in the ring's, a few millimetres of it: from far off a pale speck in the ring, nearer by a patch that comes apart into cells. It is scenery and
// says so: no name, no press, nothing modelled, and it is gone at every stop. One flat mesh and one shader, in which each cell is worked out where it is seen; as the cells fall below a few of the page's
// pixels, it goes over into their mean.

import * as THREE from "../three.js";
import { shadersOf } from "../core/making.js";
import { quiet } from "./cell_levels.js";
import { heightRound } from "./body_file.js";

/** How far the field goes on from the sheet's middle, in micrometres, and how much it hides at the most. */
const FAR = 4200, SOLID = 0.9;
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

const vertexShader = /* glsl */ `
uniform float uFar;
varying vec2 vAt;
varying vec3 vWorld;
void main() {
  vAt = position.xy * uFar;
  vec4 world = modelMatrix * vec4(vAt, 0.0, 1.0);
  vWorld = world.xyz;
  gl_Position = projectionMatrix * viewMatrix * world;
}`;

/** `SIDES`: how many sides the cells have. `vAt` is a place in the plane, in the sheet's own frame; a cell's middle lies on the sheet's lattice, moved a little by chance. */
const fragmentShader = /* glsl */ `
uniform float uFar, uPitch, uMuch, uNear, uOuter, uGone, uGlow;
uniform vec3 uColour, uCore, uSeam, uSun, uRight, uUp, uFace;
varying vec2 vAt;
varying vec3 vWorld;

vec3 chance(vec2 p) {
  uvec3 v = uvec3(uvec2(ivec2(p) + 32768), 17u) * uvec3(1597334673u, 3812015801u, 2798796415u);
  uint n = v.x ^ v.y ^ v.z;
  return vec3(uvec3(n * 1597334673u, n * 3812015801u, n * 2798796415u) >> 8u) / 16777216.0;
}
#if SIDES == 6
const vec2 STEPS[9] = vec2[9](vec2(0, 0), vec2(1, 0), vec2(-1, 0), vec2(0, 1), vec2(0, -1), vec2(1, -1), vec2(-1, 1), vec2(1, 1), vec2(-1, -1));
vec2 middle(vec2 cell) { return vec2(cell.x + 0.5 * cell.y, 0.8660254 * cell.y); }
vec2 cellOf(vec2 p) { return floor(vec2(p.x - 0.57735 * p.y, 1.1547 * p.y) + 0.5); }
#else
const vec2 STEPS[9] = vec2[9](vec2(0, 0), vec2(1, 0), vec2(-1, 0), vec2(0, 1), vec2(0, -1), vec2(1, -1), vec2(-1, 1), vec2(1, 1), vec2(-1, -1));
vec2 middle(vec2 cell) { return cell; }
vec2 cellOf(vec2 p) { return floor(p + 0.5); }
#endif

float grainAt(vec2 p) {
  vec2 whole = floor(p), t = p - whole;
  t = t * t * (3.0 - 2.0 * t);
  return mix(mix(chance(whole).z, chance(whole + vec2(1, 0)).z, t.x), mix(chance(whole + vec2(0, 1)).z, chance(whole + vec2(1, 1)).z, t.x), t.y);
}

void main() {
  vec2 p = vAt / uPitch, base = cellOf(p);
  float out_ = length(vAt), pixels = 1.0 / max(length(fwidth(p)) * 0.7071, 1e-6), seen = smoothstep(2.0, 6.0, pixels);
  // The nearest middle, and the way from it.
  vec2 at[9]; vec3 lot[9]; int own = 0; float least = 1e9;
  for (int k = 0; k < 9; k++) {
    vec2 cell = base + STEPS[k];
    lot[k] = chance(cell);
    at[k] = middle(cell) + 0.42 * (lot[k].xy - 0.5) - p;
    float way = dot(at[k], at[k]);
    if (way < least) { least = way; own = k; }
  }
  // How far the seam is, rounded where three cells meet, and which way the top slopes there.
  float sum = 0.0; vec2 lean = vec2(0.0);
  for (int k = 0; k < 9; k++) {
    if (k == own) continue;
    vec2 apart = at[k] - at[own];
    float wide = length(apart), far_ = dot(0.5 * (at[k] + at[own]), apart / max(wide, 1e-4)), share = exp(-far_ / 0.05);
    sum += share;
    lean += share * apart / max(wide, 1e-4);
  }
  float seam = -0.05 * log(max(sum, 1e-9));
  lean /= max(sum, 1e-9);
  float fall = 0.95 * exp(-max(seam, 0.0) / 0.13) + 0.24 * length(at[own]);
  vec3 up = normalize(uFace + seen * fall * (lean.x * uRight + lean.y * uUp));
  vec3 eye = normalize(cameraPosition - vWorld);
  float lit = 0.62 + 0.46 * max(dot(up, uSun), 0.0), glint = pow(max(dot(up, normalize(uSun + eye)), 0.0), 60.0), aslant = pow(1.0 - max(dot(up, eye), 0.0), 3.0);
  // What a cell looks like from near, and what is left of it from far.
  float tone = 0.9 + 0.2 * lot[own].z, wide = 0.2 + 0.05 * lot[own].x;
  float core = 1.0 - smoothstep(wide - 0.05, wide + 0.02, length(at[own] + 0.14 * (lot[own].yz - 0.5)));
  float dark = 1.0 - smoothstep(0.0, 0.085, seam);
  vec3 near_ = mix(mix(uColour * tone, uCore, 0.24 * core), uSeam, 0.44 * dark) * lit + vec3(1.0, 0.98, 0.94) * (0.12 * uGlow * glint + 0.08 * aslant);
  vec3 far_ = mix(uColour, uSeam, 0.12) * (0.62 + 0.46 * max(dot(uFace, uSun), 0.0)) + 0.01;
  // Of cells too small to be told apart a grain is left, a few of the page's pixels wide at any distance: handfuls of them, a little lighter or darker.
  float step_ = log2(max(4.0 / pixels, 1.0)), low = floor(step_), grain = mix(grainAt(p / exp2(low)), grainAt(p / exp2(low + 1.0) + 17.0), step_ - low) - 0.5;
  vec3 colour = mix(far_ * (1.1 + 0.34 * grain), near_, seen);
  // It ends cell by cell, or grain by grain, and begins where the sheet's own paler cells end.
  float rag = out_ / uFar + mix(0.1 * grain, 0.34 * (lot[own].z - 0.5), seen) * smoothstep(0.2, 0.7, out_ / uFar), edge = 1.0 - smoothstep(0.4, 0.86, rag);
  float inner = mix(smoothstep(uNear, uOuter, out_), 1.0, uGone);
  gl_FragColor = vec4(colour, ${SOLID.toFixed(2)} * uMuch * edge * inner);
  if (gl_FragColor.a < 0.004) discard;
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

/** When it is drawn: after an organ, which it lies on, and before the body's glass, whose nearest faces write their depth and would cut it (body_finish.js). */
export const ORDER = 1.5;

const sidesOf = ({ pack }) => (pack.sides === 4 ? 4 : 6);

export class Field {
  constructor(lens) {
    this.lens = lens;
    this.much = 0; // how much of it is there now: 0 at every stop
    this.own = false; // whether the species shown is the one that has it
    this.mesh = null;
    this.said = false;
    this.ahead = null; // how to call off its making, once begun
  }

  *making() {
    if (!this.lens.sheet) return void (this.ahead = null); // another species meanwhile, which has none
    if (!this.mesh) this.make();
    yield;
    yield* shadersOf(this.lens.stage.renderer, [this.mesh], this.lens.drawnHow);
  }

  /** Where nothing is drawn: from where the sheet begins to go to where the organ has come. Null for a species that has no sheet or nothing larger. */
  get stretch() {
    const { sheet, bodies, ranges, currentStops: stops } = this.lens, next = stops?.[stops.findIndex(({ id }) => id === "tissue") + 1]?.id;
    if (!sheet || !bodies?.stops.length || !ranges?.tissue?.out || !ranges[next]?.in) return null;
    return { out: ranges.tissue.out, in: ranges[next].in };
  }

  /** How much of it is to be seen at a distance. It comes as the sheet begins to go, and goes as the organ comes. */
  shareAt(distance) {
    const { stretch, lens } = this, stands = lens.currentStops.find(({ id }) => id === "tissue");
    if (!stretch) return 0;
    const stop = lens.stopView(stands).distance, from = Math.max(1.12 * stop, 0.55 * stretch.out[0]), to = Math.max(1.6 * from, stretch.out[0]);
    return smooth(Math.log(from), Math.log(to), Math.log(distance)) * (1 - smooth(Math.log(stretch.in[0]), Math.log(stretch.in[1]), Math.log(distance)));
  }

  /** How much of it is in the picture now: none while the sheet it grows out of is still being made. The body's glass stands back for it (body_stops.js): from so near it was a large shape with a hard edge, the far side of the body's own skin. */
  get weight() {
    const { lens } = this;
    return this.own && !lens.held && !lens.late && quiet(lens) ? this.shareAt(lens.stage.rig.distance) * (lens.pictureWeight ?? 1) * (1 - (lens.machine?.fade ?? 0)) : 0;
  }

  /** Before each picture (cell_living.js, `follow`); `there`: whether this is the species that has it, and in view. */
  follow(own) {
    const { lens } = this, { stage, sheet } = lens, { rig } = stage;
    this.own = own;
    if (this.mesh && sheet && this.mesh.material.defines.SIDES !== sidesOf(sheet)) this.dispose(); // another species, whose cells have other sides
    this.much = this.weight;
    const there = this.much > 0.004;
    if (there !== this.said) {
      this.said = there; // the page says that it is scenery, for as long as it is seen
      if (own) lens.onChrome?.();
    }
    if (own && !this.mesh && !this.ahead && this.stretch) this.ahead = lens.stage.meanwhile?.(this.making()) ?? null; // before anybody is on that way
    if (there && !this.mesh) this.make();
    if (this.mesh) this.mesh.visible = there;
    if (!there) return;
    const { uniforms } = this.mesh.material, { u } = lens, { pack } = sheet, zone = lens.zones.find(({ name }) => name === "tissue");
    this.lie();
    RIGHT.set(1, 0, 0).addScaledVector(FACE, -FACE.x).normalize();
    UP.crossVectors(RIGHT, FACE); // the plane's own second way: the sheet's z
    this.mesh.matrix.makeBasis(RIGHT, UP, SKY.copy(FACE).negate()).setPosition(MID.copy(FACE).multiplyScalar((sheet.heights.lid + 1) * u));
    this.mesh.matrixWorldNeedsUpdate = true;
    uniforms.uFace.value.copy(FACE);
    uniforms.uRight.value.copy(RIGHT);
    uniforms.uUp.value.copy(UP);
    uniforms.uSun.value.copy(stage.sun.position).normalize();
    uniforms.uMuch.value = this.much;
    uniforms.uPitch.value = pack.pitch * u;
    uniforms.uNear.value = pack.pitch * (sheet.rings + 0.5) * u;
    uniforms.uOuter.value = sheet.far * u;
    uniforms.uGone.value = 1 - (zone?.fade ?? 0);
    uniforms.uGlow.value = lens.finery?.row ? 1 : 0.4;
    const hue = this.colour, dark = stage.palette.dark;
    uniforms.uColour.value.copy(hue).lerp(WHITE, dark ? 0.14 : 0.4);
    uniforms.uCore.value.copy(hue).lerp(CORE, 0.55);
    uniforms.uSeam.value.copy(hue).multiplyScalar(dark ? 0.42 : 0.5);
  }

  /** Which way it faces now (`FACE`): in the ring's own plane, which lies on the skin where there is one; as long as the sheet itself is seen, in the sheet's. Returns how far an organ that leans, or is hollow, is to stand back so as not to cut either. */
  lie() {
    const { lens } = this, { sheet, u, stage: { rig } } = lens, ring = lens.bodies.ring?.points, zone = lens.zones.find(({ name }) => name === "tissue"), { out } = this.stretch;
    const [a, b, c] = ring ? [0, Math.floor(ring.length / 3), Math.floor((2 * ring.length) / 3)].map((k) => new THREE.Vector3(...ring[k])) : [];
    if (ring) FACE.crossVectors(c.sub(a), b.sub(a)).normalize();
    if (!ring || !(FACE.lengthSq() > 0.5)) FACE.set(0, 1, 0);
    if (FACE.y < 0) FACE.negate();
    const steep = (one) => Math.sqrt(Math.max(0, 1 / Math.max(0.2, one.dot(FACE)) ** 2 - 1)), sheets = 1.15 * sheet.far * u * steep(SKY.set(0, 1, 0)) * (zone?.fade ?? 0);
    MID.copy(FACE).lerp(SKY, 1 - smooth(Math.log(0.85 * out[1]), Math.log(1.6 * out[1]), Math.log(rig.distance))).normalize();
    const back = Math.max(sheets, 1.5 * rig.distance * steep(MID)) + u * this.riseOf(lens.bodies.figure?.worn?.shape, FACE);
    FACE.copy(MID);
    return back;
  }

  /** How far the organ stands back for it now, in the scene (body_stops.js, before each picture). */
  get back() {
    const much = this.weight;
    return much > 0.004 ? smooth(0, 0.3, much) * this.lie() : 0;
  }

  /** How far a hollow organ, an ear, comes up through the field toward its rim: what single vessels do on a round one does not count. */
  riseOf(shape, face) {
    const { file } = shape ?? {};
    if (!file) return 0;
    if (this.risen?.file === file) return this.risen.much;
    let much = 0;
    for (let k = 0; k < 48; k++) { const turn = (k / 24) * Math.PI, far = 0.9 * FAR; much += (far * Math.cos(turn) * face.x + heightRound(file, far / file.unit_um, turn) * file.unit_um * face.y + far * Math.sin(turn) * face.z) / 24; }
    this.risen = { file, much: Math.max(0, much) };
    return this.risen.much;
  }

  /** The colour of the sheet's own paler cells. */
  get colour() {
    return this.lens.sheet.veil ? this.lens.sheet.veil.parent.children.find((one) => one !== this.lens.sheet.veil && one.geometry === this.lens.sheet.veil.geometry)?.material.color ?? GREEN : GREEN;
  }

  make() {
    const { lens } = this, material = new THREE.ShaderMaterial({
      vertexShader, fragmentShader, transparent: true, depthWrite: false, side: THREE.DoubleSide, defines: { SIDES: sidesOf(lens.sheet) },
      uniforms: Object.fromEntries([...["uPitch", "uMuch", "uNear", "uOuter", "uGone", "uGlow"].map((name) => [name, { value: 0 }]), ["uFar", { value: FAR }], ...["uColour", "uCore", "uSeam"].map((name) => [name, { value: new THREE.Color() }]), ...["uSun", "uRight", "uUp", "uFace"].map((name) => [name, { value: new THREE.Vector3() }])]),
    });
    material.userData.noContact = true;
    this.mesh = Object.assign(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material), { visible: false, renderOrder: ORDER, frustumCulled: false, matrixAutoUpdate: false, raycast() {} });
    this.mesh.userData.unpickable = true;
    lens.root.add(this.mesh);
  }

  dispose() {
    this.ahead?.();
    this.ahead = null;
    if (!this.mesh) return;
    this.mesh.removeFromParent();
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
    this.mesh = null;
  }
}
const FACE = new THREE.Vector3(), RIGHT = new THREE.Vector3(), UP = new THREE.Vector3(), SKY = new THREE.Vector3(), MID = new THREE.Vector3(), WHITE = new THREE.Color(0xffffff), GREEN = new THREE.Color(0x6fc4b4), CORE = new THREE.Color(0x4a5a86);
