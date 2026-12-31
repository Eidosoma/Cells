// What a living cell drawn to scale (cell_living.js) shows near the eye, where the picture's dots come to an end and its close-up is still far off: things at their true size, as densely as they stand
// in a cell, in the neighbourhood of the way from a mitochondrion to the membrane's close-up. They lie on the cut face, as a thin slice of the cytoplasm would.
//
//   dots        some of the proteins and of the fuel, for the way between: each stands for many
//   ribosomes   every one in a slice 100 nm thick: 900 to a cubic micrometre, as in a human cell line with its 3 million (2018, 10.1016/j.cell.2018.05.042) if its volume is about 3,300 µm³
//   proteins    every one in a slice 10 nm thick: 3 million to a cubic micrometre (2013, 10.1002/bies.201300066: 2 to 4 million). Here they turn one another back, for they take up a sixth of the room
//   fuel        ATP, every one: 3.2 mM, the mean of many studies of mammals' cells (1994, 10.1007/BF00928361)
//   ions        one in twenty of the 150 mM on either side of the membrane
//   lipids      the close-up's own heads and tails: each is held in its place by the rest and rattles there, and now and then changes places with the next
//
// Which stretch of the cell is drawn so, the slices, the shapes (a few balls each, no protein in particular) and how the sizes spread are the picture's choice. The counted slices of the small cells are
// not touched by this (parts/proteins.js): a cell drawn `fine` has none of it.
//
// How it is drawn cheaply: each kind is one mesh of flat squares that face the eye, and the balls are worked out in the shader, with their depth. All of it hangs in the cell's own zone and goes with it.

import * as THREE from "../three.js";
import { CHANNEL, CUT, PUMP, closeUpAngle } from "./cell_layout.js";
import { seeded } from "./parts/geometry.js";
import { betweenCells } from "./cell_rooms.js";
import { Crowd, Walkers, chanceOf } from "./cell_walk.js";

const NM = 1e-3; // of a micrometre
/** To a cubic micrometre. */
const COUNTS = { ribosome: 900, protein: 3e6, atp: 3.2e-3 * 6.022e8, ion: (0.15 * 6.022e8) / 20 };
/** The shapes: balls as x, y, z and radius, in nanometres. */
const SHAPES = {
  protein: [[0, 0, 0, 1.9], [1.35, 0.7, 0.3, 1.35], [-1.1, 0.95, -0.6, 1.3], [-0.3, -1.25, 0.85, 1.2]],
  ribosome: [[0, -2.4, 0, 10.4], [4.2, 0.6, 2.4, 7.4], [-0.6, 8.8, 0.6, 6.4], [4.6, 8.2, -1.6, 4.6]],
  atp: [[0.36, 0, 0, 0.44], [-0.36, 0.1, 0, 0.36]],
  ion: [[0, 0, 0, 0.22]],
  lipid: [[0, 0, 0, 0.4]],
};
/** How large on the page, in its pixels, a kind must be drawn to come in, and to be there whole; and the way across it in nanometres. */
const SEEN = { ribosome: [1.8, 3.4, 27], protein: [8, 14, 5], atp: [2.2, 4.5, 1.6], ion: [2.4, 4.5, 0.44], lipid: [1.6, 3, 0.8] };
/**
 * How much longer than by the measured pace a protein's own steps are, so that among its neighbours, which turn many of them back, it gets on at that pace. In a crowd one goes farther at first, before it
 * has met its neighbours, than it keeps up; so the pace is made right for the time somebody looks on (WATCHED, cell_walk.js), in which one alone would go `way` nanometres. Of steps of `far` nanometres so large
 * a part of the pace is left: measured on this crowd for steps of 0.06 to 5 and ways of 1.5 to 40, one step of each at a time (31 December 2026; tests/cell_walk.test.mjs), and the length asked for is the one with
 * which the measured pace comes out. A step past some neighbours is found room for one time in four, however long it is; the longest go as far as the slice is thick. Of
 * `many` steps that one takes while the others stand, some more are lost.
 */
const left = (far, way) => Math.min(1, 0.255 + 0.47 * Math.exp(-far / 1.3) + 0.23 / (way + 0.2)); // over a shorter way than those, at the slowest speed to choose, all of it: few have met a neighbour yet
export function among(bare, way = Infinity, many = 1) {
  const own = Math.min(bare, 2.6);
  let far = own;
  for (let k = 0; k < 8; k++) far = own / Math.sqrt(left(far, way) * (0.88 + 0.12 / many));
  return far;
}
/** How long a step of an ion between the cells is at most, to scale, when it goes by itself: as long as a cleft is wide, whose sides are mirrors to it. Steps of a third of that go as far, to within 3 %, and are in the corners' gaps as often. */
export const BETWEEN = 0.04;
/** So far, in micrometres, round the line from the channel to the pump no ribosome is drawn that would stand between them and the eye: at the clock of that stop one would hang there for minutes. */
const HOLE = 0.01;
/** How far a lipid is held to its place, in nanometres (the picture's choice: small beside the way to the next), and how far one place is from the next (as the close-up draws them). */
const HELD = 0.12, APART = 0.85;

const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

// ------------------------------------------------------------ balls

const vertexShader = /* glsl */ `
attribute vec3 iAt; attribute vec4 iTurn; attribute vec3 iLook;
uniform vec4 uBalls[BALLS]; uniform float uRound, uPixel, uThin, uHole, uMuch; uniform vec3 uMiddle, uBefore[2];
varying vec2 vSpot; varying vec3 vBall[BALLS]; varying vec3 vView; varying float vSize, vTone, vMuch, vLow;
void main() {
  float size = iLook.x, much = 1.0 - smoothstep(0.55, 1.0, length(iAt - uMiddle) / uThin);
  much *= step(iLook.z, much * 1.02);
  vec4 middle = modelViewMatrix * vec4(iAt, 1.0);
  if (uHole > 0.0) { // what would stand right before the channel and the pump, nearer to the eye than they are, is left out, as from any cut
    vec4 one = modelViewMatrix * vec4(uBefore[0], 1.0), other = modelViewMatrix * vec4(uBefore[1], 1.0);
    float near_ = one.z / middle.z, hole = uHole * (1.0 - smoothstep(0.2, 0.45, -one.z));
    vec2 way = other.xy - one.xy, off = middle.xy * near_ - one.xy;
    float gap = length(off - way * clamp(dot(off, way) / dot(way, way), 0.0, 1.0)) - uRound * size * near_;
    much *= max(smoothstep(0.7 * hole, hole + 1e-5, gap), smoothstep(0.98, 1.02, middle.z / one.z));
  }
  float round_ = uRound * size, least = 0.75 * uPixel * -middle.z; // never less than a pixel and a half across
  for (int k = 0; k < BALLS; k++) {
    vec3 b = uBalls[k].xyz, t = 2.0 * cross(iTurn.xyz, b);
    vBall[k] = size * (mat3(viewMatrix) * (b + iTurn.w * t + cross(iTurn.xyz, t)));
  }
  float wide = max(round_, least);
  vSpot = position.xy * wide * 1.02;
  vSize = size * wide / round_;
  vTone = iLook.y;
  vMuch = much * (round_ * round_) / (wide * wide);
  vLow = iAt.y;
  vView = middle.xyz;
  gl_Position = much * uMuch > 0.0 ? projectionMatrix * vec4(middle.xy + vSpot, middle.z, 1.0) : vec4(0.0, 0.0, 2.0, 1.0);
}`;
const fragmentShader = /* glsl */ `
uniform vec4 uBalls[BALLS]; uniform float uRound, uMuch; uniform vec3 uColour, uFloor, uSun, uSky; uniform vec2 uHeights; uniform mat4 projectionMatrix;
varying vec2 vSpot; varying vec3 vBall[BALLS]; varying vec3 vView; varying float vSize, vTone, vMuch, vLow;
void main() {
  float high = -1e9, soft = max(fwidth(vSpot.x), 1e-9), edge = 0.0; vec3 up = vec3(0.0, 0.0, 1.0);
  for (int k = 0; k < BALLS; k++) {
    float r = uBalls[k].w * vSize; vec2 off = vSpot - vBall[k].xy; float way = length(off);
    edge = max(edge, clamp((r - way) / soft + 0.5, 0.0, 1.0));
    if (way > r) continue;
    float z = sqrt(r * r - way * way);
    if (vBall[k].z + z > high) { high = vBall[k].z + z; up = vec3(off, z) / r; }
  }
  if (edge < 0.05) discard;
  if (high < -1e8) high = 0.0;
  float all = uRound * vSize, deep = clamp((high + all) / (2.0 * all), 0.0, 1.0), low = clamp((vLow - uHeights.x) / (uHeights.y - uHeights.x), 0.0, 1.0);
  vec3 half_ = normalize(uSun + vec3(0.0, 0.0, 1.0));
  float lit = 0.5 + 0.18 * dot(up, uSky) + 0.52 * max(dot(up, uSun), 0.0), glint = pow(max(dot(up, half_), 0.0), 36.0), aslant = pow(1.0 - max(up.z, 0.0), 3.0);
  vec3 colour = uColour * vTone * lit * mix(0.66, 1.04, deep) + 0.16 * glint + 0.1 * aslant * uColour;
  colour = mix(mix(uFloor, colour, 0.62), colour, low);
  gl_FragColor = vec4(colour, edge * vMuch * uMuch);
  if (gl_FragColor.a < 0.02) discard;
  vec4 spot = projectionMatrix * vec4(vView.xy, vView.z + high, 1.0);
  gl_FragDepth = max(1.0e-6, 0.5 * spot.z / spot.w + 0.5); // never at nought, however near the eye: that is what the places that stay hold, in a picture drawn only where something moved (core/partly.js)
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

/** One kind, drawn: `count` of them, each a few balls, whose sizes are in micrometres whatever the cell's own unit is. `middle`, `thin`: round where and how far out they thin out to nothing, in the cell's frame. */
class Balls {
  constructor(shape, count, { middle, thin, heights, order, seed, sizes = null, before = null }) {
    const quad = new THREE.PlaneGeometry(2, 2), geometry = new THREE.InstancedBufferGeometry(), random = seeded(seed), look = new Float32Array(3 * count), turn = new Float32Array(4 * count);
    geometry.index = quad.index;
    geometry.setAttribute("position", quad.attributes.position);
    for (let k = 0; k < count; k++) {
      look.set([sizes?.[k] ?? 1, 0.84 + 0.32 * random(), random()], 3 * k);
      const a = random(), b = 2 * Math.PI * random(), c = 2 * Math.PI * random(); // any way round is as likely as any other
      turn.set([Math.sqrt(1 - a) * Math.sin(b), Math.sqrt(1 - a) * Math.cos(b), Math.sqrt(a) * Math.sin(c), Math.sqrt(a) * Math.cos(c)], 4 * k);
    }
    const own = (name, array, size) => geometry.setAttribute(name, Object.assign(new THREE.InstancedBufferAttribute(array, size), { usage: THREE.DynamicDrawUsage }));
    own("iAt", new Float32Array(3 * count), 3);
    own("iTurn", turn, 4);
    own("iLook", look, 3);
    geometry.instanceCount = count;
    const balls = SHAPES[shape].map(([x, y, z, r]) => new THREE.Vector4(x, y, z, r).multiplyScalar(NM));
    this.uniforms = { uBalls: { value: balls }, uRound: { value: Math.max(...balls.map((one) => Math.hypot(one.x, one.y, one.z) + one.w)) }, uPixel: { value: 0 }, uThin: { value: thin }, uMiddle: { value: middle }, uHole: { value: before ? HOLE : 0 }, uBefore: { value: before ?? [middle, middle] }, uMuch: { value: 0 }, uHeights: { value: new THREE.Vector2(...heights) }, ...Object.fromEntries(["uColour", "uFloor"].map((name) => [name, { value: new THREE.Color() }])), uSun: { value: new THREE.Vector3() }, uSky: { value: new THREE.Vector3() } };
    const material = new THREE.ShaderMaterial({ uniforms: this.uniforms, vertexShader, fragmentShader, defines: { BALLS: balls.length }, transparent: true, depthWrite: true });
    material.userData.noContact = true;
    this.turns = turn;
    this.mesh = Object.assign(new THREE.Mesh(geometry, material), { renderOrder: order, frustumCulled: false, raycast() {}, visible: false });
    this.mesh.userData.unpickable = true;
    // What draws a picture only where something moved (core/partly.js) is told where each square is: the sums of the shader.
    const { iAt, iTurn } = geometry.attributes, wide = 1.02 * this.uniforms.uRound.value;
    this.mesh.userData.squares = { at: iAt, turn: iTurn, wide: Float32Array.from({ length: count }, (_, k) => wide * look[3 * k]), least: 1.02 * 0.75 };
  }

  /** Whether its colours or how much of it is there are others than when this was last asked: nobody else sees what only its shader is told. */
  changed() {
    const { uMuch, uColour, uFloor } = this.uniforms, had = this.told;
    this.told = [uMuch.value, ...uColour.value, ...uFloor.value].join();
    return this.told !== had;
  }
}

/** Walkers drawn as balls. `place` puts one of theirs in the cell's frame, where they walk in another. */
class BallCrowd extends Crowd {
  constructor(walkers, balls, place) {
    super(walkers);
    Object.assign(this, { balls, place, zone: { fade: 0 } });
    this.write();
  }

  write() {
    const { iAt, iTurn } = this.balls.mesh.geometry.attributes, { shown, place, walkers } = this;
    if (!place) iAt.array.set(shown);
    else for (let i = 0; i < shown.length; i += 3) place(shown[i], shown[i + 1], shown[i + 2], iAt.array, i);
    iAt.needsUpdate = true;
    if (walkers.turn) iTurn.array.set(this.turned), (iTurn.needsUpdate = true);
  }

  home() {
    super.home();
    this.write();
  }

  /** One of them drawn somewhere, in the cell's frame. */
  put(k, [x, y, z]) {
    const { iAt } = this.balls.mesh.geometry.attributes;
    iAt.setXYZ(k, x, y, z).needsUpdate = true;
  }

  /** Whether the shader leaves one of them in the picture: the same sums as its own. */
  drawn(k) {
    const { mesh, uniforms: { uMuch, uMiddle, uThin, uHole, uBefore, uRound } } = this.balls, { iAt, iLook } = mesh.geometry.attributes, at = P.fromBufferAttribute(iAt, k), there = 1 - smooth(0.55, 1, at.distanceTo(uMiddle.value) / uThin.value);
    if (!mesh.visible || uMuch.value < 0.3 || there < 0.5 || iLook.getZ(k) > there * 1.02) return false;
    if (!uHole.value) return true;
    const [one, other] = uBefore.value.map((place, n) => BEFORE[n].copy(place).applyMatrix4(mesh.modelViewMatrix)), middle = at.applyMatrix4(mesh.modelViewMatrix), near = one.z / middle.z, hole = uHole.value * (1 - smooth(0.2, 0.45, -one.z));
    const x = other.x - one.x, y = other.y - one.y, a = middle.x * near - one.x, b = middle.y * near - one.y, along = Math.min(1, Math.max(0, (a * x + b * y) / (x * x + y * y)));
    return middle.z / one.z > 1 || Math.hypot(a - x * along, b - y * along) - uRound.value * iLook.getX(k) * near > 0.85 * hole;
  }

  get things() {
    return [this.balls.mesh];
  }

  /** A little less than the ball that holds all of it. */
  half(k) {
    return 0.8 * this.balls.uniforms.uRound.value * this.balls.mesh.geometry.attributes.iLook.getX(k);
  }
}
const P = new THREE.Vector3(), BEFORE = [new THREE.Vector3(), new THREE.Vector3()];

// ------------------------------------------------------------ rooms

/**
 * The slice of cytoplasm in front of the membrane's close-up, in lengths along the membrane, up, and out of the cell; `solid`: what stands in it (along, out, radius), held off by `clear`. `apart(k, n)`: how
 * near two walkers may come, or none. Its other edges are open: what goes out there is replaced by what comes in.
 */
const MOST_NEAR = 24; // more proteins than find room in one square, and an empty place
export class Slice {
  constructor({ along, heights, out, solid = [], clear = 0, radii = null, touch = 1, nm = NM }) {
    Object.assign(this, { along, heights, out, solid, clear, radii, touch });
    if (radii) {
      this.wide = 2 * touch * radii.reduce((most, one) => Math.max(most, one), 0);
      this.size = [Math.ceil((2 * along) / this.wide) + 1, Math.ceil((out[1] - out[0]) / this.wide) + 1];
      this.bins = new Int32Array(MOST_NEAR * this.size[0] * this.size[1]).fill(-1); // of each square of the slice, who is in it: the first empty place ends its list
      this.where = new Int32Array(radii.length).fill(-1);
      this.at_ = new Float64Array(3 * radii.length);
    }
    this.at = (x, y, z, k) => (this.open(x, y, z) && (!radii || this.free(x, y, z, k)) ? 1 : 0);
    this.flat = heights; // a floor and a lid turn back what comes to them as a mirror does, so that nothing is lost of its way along them
    if (radii) this.among = (far, way, many) => among(far / nm, way / nm, many) * nm;
    if (radii) this.taken = (k, x, y, z) => this.put(k, x, y, z);
  }

  open(x, y, z) {
    const { along, heights, out, solid, clear } = this;
    if (x < -along || x > along || y < heights[0] || y > heights[1] || z < out[0] || z > out[1]) return false;
    for (const [a, c, radius] of solid) if ((x - a) ** 2 + (z - c) ** 2 < (radius + clear) ** 2) return false;
    return true;
  }

  bin(x, z) {
    return Math.floor((z - this.out[0]) / this.wide) * this.size[0] + Math.floor((x + this.along) / this.wide);
  }

  /** Whether walker k has room there among the others. */
  free(x, y, z, k) {
    const { bins, size: [across, deep], radii, at_: at, touch, wide, along, out } = this, i = Math.floor((x + along) / wide), j = Math.floor((z - out[0]) / wide), own = radii[k];
    for (let b = Math.max(0, j - 1), last = Math.min(deep - 1, j + 1); b <= last; b++) for (let a = Math.max(0, i - 1), end = Math.min(across - 1, i + 1); a <= end; a++) {
      for (let p = MOST_NEAR * (b * across + a), n = bins[p]; n >= 0; n = bins[++p]) {
        if (n === k) continue;
        const dx = x - at[3 * n], dy = y - at[3 * n + 1], dz = z - at[3 * n + 2], room = touch * (own + radii[n]);
        if (dx * dx + dy * dy + dz * dz < room * room) return false;
      }
    }
    return true;
  }

  put(k, x, y, z) {
    const { where, bins } = this, bin = this.bin(x, z);
    this.at_[3 * k] = x;
    this.at_[3 * k + 1] = y;
    this.at_[3 * k + 2] = z;
    if (bin === where[k]) return;
    this.drop(k);
    let p = MOST_NEAR * bin;
    while (bins[p] >= 0) p++;
    bins[p] = k;
    where[k] = bin;
  }

  /** Walker k is not in the slice, and nobody's neighbour. */
  drop(k) {
    const { where, bins } = this, had = where[k];
    if (had < 0) return;
    let p = MOST_NEAR * had, end;
    while (bins[p] !== k) p++;
    for (end = p; bins[end + 1] >= 0; end++);
    bins[p] = bins[end];
    bins[end] = -1;
    where[k] = -1;
  }

  /** Places for `count` of them by chance, in pieces; the last few where a crowd is too dense for them are left out. */
  *places(count, random) {
    const { along, heights, out } = this, places = [];
    for (let k = 0; k < count; k++) {
      for (let tries = 0; tries < 200; tries++) {
        const x = (2 * random() - 1) * along, y = heights[0] + random() * (heights[1] - heights[0]), z = out[0] + random() * (out[1] - out[0]);
        if (!this.at(x, y, z, k)) continue;
        if (this.radii) this.put(k, x, y, z);
        places.push(x, y, z);
        break;
      }
      if (places.length < 3 * (k + 1)) break;
      if (k % 500 === 499) yield;
    }
    return places;
  }
}

// ------------------------------------------------------------ lipids

/** The heads of the close-up and the tails that hang on them. A head is held to its place by the others: a walk on a spring at the pace of a lipid. And two neighbours change places, as often as makes that pace of a walk from place to place. */
export class Lipids {
  constructor({ heads, tails, lines, pace, unit, side, out, chance }) {
    const places = heads.count, base = heads.instanceMatrix.array.slice();
    Object.assign(this, { heads, tails, things: [heads, lines], pace, unit, side, out, base, chance, had: tails.array.slice(), off: new Float64Array(3 * places), next: new Int32Array(places).fill(-1), zone: null, walkers: { only: null, count: places, pace }, waits: 0, swaps: 0 });
    // The place beside each in the same leaflet, where there is one: not across a channel.
    for (let k = 0; k < places; k++) for (let n = k + 1; n < Math.min(places, k + 3); n++) if (Math.abs(Math.hypot(...[12, 13, 14].map((i) => base[16 * n + i] - base[16 * k + i])) - APART * unit * NM) < 0.1 * unit * NM) this.next[k] = n;
  }

  step(dt) {
    const { off, chance, pace, unit, next } = this, reach = HELD * unit * NM, apart = APART * unit * NM, keep = Math.exp((-pace * dt) / reach ** 2), kick = reach * Math.sqrt(1 - keep * keep), often = 1 - Math.exp((-pace * dt) / apart ** 2);
    for (let i = 0; i < off.length; i++) off[i] = off[i] * keep + kick * chance.next();
    for (let k = 0; k < next.length; k++) {
      const n = next[k];
      if (n < 0 || chance.even() >= often) continue;
      // Each is now held to the other's place, and gets there past the other: one above, one below.
      const [a, b] = [[...off.slice(3 * k, 3 * k + 3)], [...off.slice(3 * n, 3 * n + 3)]], over = 0.5 * apart;
      off.set([b[0] + apart, b[1] + over, b[2]], 3 * k);
      off.set([a[0] - apart, a[1] - over, a[2]], 3 * n);
      this.swaps++;
    }
    this.write();
  }

  write() {
    const { heads, tails, base, had, off, side, out } = this, { array } = heads.instanceMatrix, line = tails.array;
    for (let k = 0; k < this.next.length; k++) {
      const a = off[3 * k], up = off[3 * k + 1], c = off[3 * k + 2], x = a * side.x + c * out.x, z = a * side.z + c * out.z, i = 16 * k + 12, j = 6 * k;
      array[i] = base[i] + x;
      array[i + 1] = base[i + 1] + up;
      array[i + 2] = base[i + 2] + z;
      line[j] = had[j] + x;
      line[j + 1] = had[j + 1] + up;
      line[j + 2] = had[j + 2] + z;
      line[j + 3] = had[j + 3] + 0.4 * x;
      line[j + 4] = had[j + 4] + 0.4 * up;
      line[j + 5] = had[j + 5] + 0.4 * z;
    }
    heads.instanceMatrix.needsUpdate = tails.needsUpdate = true;
  }

  home() {
    this.off.fill(0);
    this.write();
  }
}

// ------------------------------------------------------------ all of it

export class Near {
  constructor(lens, cell, zone) {
    Object.assign(this, { lens, cell, zone, kinds: [], dots: [], crowds: {}, much: 0, on: 0 }); // `dots`: some more of the picture's own, which hang in the cell; `crowds`: of a kind, all its dots, which give way where the things themselves are drawn; `much`: how far the proteins themselves are there, at their full number
    this.group = new THREE.Group();
    this.group.userData.unpickable = true;
  }

  /** What it holds, in pieces: `add` takes each crowd. `sources`: for a kind, the material in the picture whose colour it has. `toward`: where the way to the close-up comes from, in the cell's frame. */
  *making({ rooms, paces, turnsOf, add, sources, toward, seed }) {
    const { lens, cell } = this, { frame, walls: { layout } } = cell, { outline } = frame, { u } = frame, nm = NM / u, angle = closeUpAngle((id) => lens.capabilityByPart.has(id)), here = outline.reach(angle), patch = outline.point(angle);
    const strip = (x, y, z, into, i) => { const at = outline.spot(here + x, z, y); into[i] = at.x, (into[i + 1] = at.y), (into[i + 2] = at.z); };
    /** The other way round: how far along the membrane from the close-up, and how far out of it, a place is. */
    const lay = (x, z) => {
      let s = outline.reach(Math.atan2(z, x)), out = 0;
      for (let n = 0; n < 3; n++) {
        const { x: a, z: b, facing } = outline.at(s), c = Math.cos(facing), d = Math.sin(facing);
        s += (z - b) * c - (x - a) * d;
        out = (x - a) * c + (z - b) * d;
      }
      const along = s - here;
      return [along - Math.round(along / outline.length) * outline.length, out];
    };
    /**
     * What one of a slice walks in while somebody follows it (cell_walk.js, `Alone`): the cell's own room, and what stands in the membrane. The slice's edges are the picture's choice, and are none to it. Its steps are as
     * short as in the slice while the time that goes by in a picture is short, and as long as anywhere in the cell when it is not; among the proteins others turn it back as long as they are the shorter.
     */
    const alone = (slice, base, { solid, clear, fine, coarse }) => (k) => {
      const near = (x, z) => (x - patch.x) ** 2 + (z - patch.z) ** 2 < (300 * nm) ** 2, stood = (x, z) => { const [a, c] = lay(x, z); return solid.some(([b, d, radius]) => (a - b) ** 2 + (c - d) ** 2 < (radius + clear) ** 2); };
      const walls = { crosses: base.crosses, left: base.left, at: (x, y, z) => { const own = base.at(x, y, z, k); return own === 1 && near(x, z) && stood(x, z) ? 0 : own; } };
      if (base.mirror) walls.mirror = (at, to) => base.mirror(at, to) && !(near(to[0], to[2]) && stood(to[0], to[2]));
      const full = slice.radii && { ...walls, among: slice.among, at: (x, y, z) => { const own = walls.at(x, y, z); if (own !== 1 || !near(x, z)) return own; const [a, c] = lay(x, z); return slice.free(a, y, c, k) ? 1 : 0; } };
      return {
        room: walls,
        reach: coarse,
        /** Before each picture: its steps, and who turns it back. */
        before(walker, dt) {
          walker.reach = Math.min(coarse, Math.max(fine, Math.sqrt((2 * walker.pace * dt) / 64)));
          if (!full) return;
          const [x, y, z] = walker.at, [a, c] = lay(x, z), in_ = near(x, z) && slice.open(a, y, c);
          walker.room = walker.reach === fine && full.at(x, y, z) ? full : walls;
          if (in_) slice.put(k, a, y, c);
          else slice.drop(k);
        },
      };
    };
    const inward = (thick, clear) => rooms.room({ clear, high: CUT + thick * nm }), own = ([x, y, z]) => { const [a, c] = lay(x, z); return [a, y, c]; };
    const kind = (name, places, { place = null, middle, thin, heights, sizes, before, order = 5, ...walk }) => {
      const balls = new Balls(name, places.length / 3, { middle, thin, heights, order, seed: (seed += 1), sizes, before }), source = sources[name];
      const crowd = Object.assign(new BallCrowd(new Walkers(places, { ...walk, seed: (seed += 1), faces: walk.turns ? balls.turns : null }), balls, place), { kind: name, part: source?.part?.entity.id, own: place && own });
      this.kinds.push({ name, crowd, balls, source });
      this.group.add(balls.mesh);
      return crowd;
    };
    const lying = (thick) => [CUT + 0.4 * nm, CUT + thick * nm];

    // Ribosomes, and dots for what is too small there: round a place a little way off the close-up, toward the mitochondrion.
    const wide = 4.6 / u, mid = patch.clone().lerp(toward, 0.55).setY(CUT), random = seeded(977);
    const scattered = function* (count, room) {
      const places = [];
      for (let k = 0; k < count; k++) {
        const x = mid.x + (2 * random() - 1) * wide, z = mid.z + (2 * random() - 1) * wide, y = CUT + (13 + random() * 87) * nm;
        if ((x - mid.x) ** 2 + (z - mid.z) ** 2 < wide * wide && room.at(x, y, z) === 1) places.push(x, y, z);
        if (k % 1500 === 1499) yield;
      }
      return places;
    };
    {
      const room = rooms.room({ clear: 0.014 / u, low: CUT, high: CUT + 113 * nm }), places = yield* scattered(Math.round(COUNTS.ribosome * 0.087 * (2 * wide * u) ** 2), room);
      const crowd = kind("ribosome", places, { pace: paces.ribosome, turns: turnsOf(0.25, 0.0125), reach: 0.12, room, middle: mid, thin: wide, heights: [CUT - 60 * nm, CUT + 100 * nm], before: [0, 24 * nm].map((x) => { const at = []; strip(x, CUT, 0, at, 0); return new THREE.Vector3(...at); }), order: 4 });
      yield* add(Object.assign(crowd, { alone: () => ({ room: inward(113, 0.014 / u), reach: 0.12 }) }));
    }

    // Before the membrane: the proteins, each by its own size, then the fuel and the ions between them.
    const skin = 2.4 * nm, stands = [[0, 0, (CHANNEL.length / 2) * nm], [24 * nm, -PUMP.lobes[1][0] * nm, PUMP.lobes[1][1] * nm], [24 * nm, 0, PUMP.lobes[0][1] * nm], [24 * nm, -PUMP.lobes[2][0] * nm, PUMP.lobes[2][1] * nm]], middle = patch.clone().setY(CUT);
    {
      const along = 180 * nm, out = [-245 * nm, -skin - 2.6 * nm], heights = [CUT + 2.7 * nm, CUT + 10.5 * nm], count = Math.round(COUNTS.protein * (2 * along * (out[1] - out[0]) * 10 * nm) * u ** 3);
      const sizes = Float32Array.from({ length: count }, () => 0.72 + 0.62 * random() ** 1.7), room = new Slice({ along, heights, out, solid: stands, clear: 2.5 * nm, radii: sizes.map((size) => 2.5 * nm * size), touch: 0.92, nm }), places = yield* room.places(count, random);
      const crowd = kind("protein", places, { pace: paces.protein, turns: 1 / (6 * 36e-9), reach: 0.7 * nm, most: 12, room, place: strip, middle, thin: 200 * nm, heights: lying(10.5), sizes });
      yield* add(Object.assign(crowd, { alone: alone(room, inward(10.5, skin + 2.6 * nm), { solid: stands, clear: 2.5 * nm, fine: 0.4 * nm, coarse: 0.12 }) }));
    }
    for (const [name, along, deep, thick, pace] of [["atp", 90, 110, 9, paces.atp], ["ion", 66, 62, 6, paces.inside]]) {
      const size = SEEN[name][2] / 2, heights = [CUT + (0.4 + size) * nm, CUT + thick * nm], out = [-deep * nm, -skin - size * nm], room = new Slice({ along: along * nm, heights, out, solid: stands, clear: size * nm });
      const places = yield* room.places(Math.round(COUNTS[name] * 2 * along * deep * thick * nm ** 3 * u ** 3), random);
      const crowd = kind(name, places, { pace, reach: 1.6 * nm, most: 16, room, place: strip, middle, thin: 1.25 * Math.max(along, deep) * nm, heights: lying(thick) });
      yield* add(Object.assign(crowd, { alone: alone(room, inward(thick, skin + size * nm), { solid: stands, clear: size * nm, fine: 0.8 * nm, coarse: 0.12 }) }));
    }
    {
      // Sodium outside, as far as the next cell.
      const heights = [CUT + 0.6 * nm, CUT + 6 * nm], room = new Slice({ along: 66 * nm, heights, out: [skin + 0.3 * nm, 38 * nm], solid: stands, clear: 0.3 * nm }), places = yield* room.places(Math.round(COUNTS.ion * 132 * 36 * 6 * nm ** 3 * u ** 3), random);
      const crowd = kind("ion", places, { pace: paces.ion, reach: 1.6 * nm, most: 24, room, place: strip, middle, thin: 82 * nm, heights: lying(6) });
      yield* add(Object.assign(crowd, { part: lens.capabilityByPart.get("extracellular")?.id ?? crowd.part, alone: alone(room, betweenCells({ layout, clear: skin + 0.3 * nm }), { solid: stands, clear: 0.3 * nm, fine: 0.8 * nm, coarse: BETWEEN }) }));
    }

    // The membrane goes on to both sides of the close-up's own heads, and those are loose.
    {
      const places = [];
      for (let index = 71; index <= 330; index++) for (const way of [1, -1]) for (const leaflet of [1.9, -1.9]) { const at = outline.spot(here + way * index * APART * nm, leaflet * nm, CUT + 0.5 * nm); places.push(at.x, at.y, at.z); }
      const balls = new Balls("lipid", places.length / 3, { middle, thin: 290 * nm, heights: [CUT - 5 * nm, CUT], order: 4, seed: (seed += 1) });
      balls.mesh.geometry.attributes.iAt.array.set(places);
      this.kinds.push({ name: "lipid", balls, source: sources.lipid });
      this.group.add(balls.mesh);
    }
    const { heads, tails, lines } = cell.molecule.lipids ?? {};
    if (heads) {
      const crowd = new Lipids({ heads, tails, lines, pace: paces.lipid, unit: 1 / u, side: outline.tangent(angle), out: outline.normal(angle), chance: chanceOf((seed += 1)) });
      crowd.zone = lens.zones.find(({ name, mode }) => name === "molecules" && mode === layout.mode);
      yield* add(crowd);
    }
    this.zone.root.add(this.group);
    yield;
  }

  /** Before each picture: how much of each kind is there, by how large it is on the page, and its colours. `on`: how far the way in is begun, 0 at the cell's own stop, where the dots for that way are not there yet. */
  follow(shows, on = 0) {
    const { lens } = this, { stage } = lens, { camera, rig } = stage, perPixel = (2 * rig.distance * Math.tan((camera.fov * Math.PI) / 360)) / Math.max(1, stage.height), cell = this.zone.fade;
    this.group.visible = shows;
    this.much = 0;
    this.changed = false; // whether something of it looks other than in the last picture, that did not move
    for (const dots of this.dots) dots.visible = shows && on > 0;
    this.on = shows ? on : 0;
    if (!shows) return this.giveWay({});
    // What a kind needs of the card for its first picture is made while the eye rests, one kind a picture, with nothing of it seen: on the way in it would hold the page.
    const share = {}, rests = this.from === rig.distance, first = rests ? this.kinds.find(({ balls }) => !balls.drawn) : null;
    this.from = rig.distance;
    VIEW.setFromMatrix4(camera.matrixWorldInverse);
    for (const { name, crowd, balls, source } of this.kinds) {
      const [from, to, across] = SEEN[name], much = cell * smooth(from, to, (across * NM) / perPixel), { uniforms, mesh } = balls;
      if (crowd) crowd.zone.fade = much;
      share[name] = much;
      if (name === "protein") this.much = much;
      mesh.visible = much > 0.01 || balls === first?.balls;
      if (!mesh.visible) continue;
      balls.drawn = true;
      uniforms.uMuch.value = much > 0.01 ? much * (source?.part?.dim ? 0.3 : 1) : 0;
      uniforms.uPixel.value = perPixel / rig.distance;
      uniforms.uColour.value.copy(source.material.color).lerp(WHITE, PALER[name] ?? 0); // a dot's colour is made to be seen small
      uniforms.uFloor.value.copy(source.floor?.color ?? source.material.color);
      uniforms.uSun.value.copy(stage.sun.position).normalize().applyMatrix3(VIEW);
      uniforms.uSky.value.set(0, 1, 0).applyMatrix3(VIEW);
      if (balls.changed()) this.changed = true;
    }
    this.giveWay(share);
  }

  /** The dots that stand for many of a kind go, one after another, as the things themselves come: nothing is there twice. */
  giveWay(share) {
    for (const [kind, crowd] of Object.entries(this.crowds)) for (const dots of crowd) {
      const there = (1 - (share[kind] ?? 0)) * (this.dots.includes(dots) ? this.on : 1);
      dots.geometry.setDrawRange(0, there < 1 ? Math.round(there * dots.geometry.attributes.position.count) : Infinity);
    }
  }
}
const VIEW = new THREE.Matrix3(), WHITE = new THREE.Color(0xffffff), PALER = { ribosome: 0.2, protein: 0.12 };
