// A living cell (`living=1` in the address; the human cell is the first): above Standard, what is small and loose in the cell trembles
// about its own place, and at the best level what is held sways a little, all together. It is the picture's choice, as the words beside
// the look's switch say: nothing here is a run, and nothing goes anywhere. It is worn with the look (cell_levels.js), only while colour
// says the kind of part and no flux and no saved run shows, and it is moved by the graphics card: the page gives it a clock and two amounts.
//
// How fast. Each loose thing walks at random within a small room round its place: how wide that room is (`spread`) is the picture's choice,
// and how soon it has crossed it follows from how fast things of its size were measured to diffuse, slowed by one factor for them all.
// A thing twice as near is seen to go twice as far, so on the way in the factor grows with the square of how much nearer the eye is, as a bar of
// scale changes with the zoom, and the words say what it is now. The figures, each from one study or a few, and so an indication:
//   27 µm²/s     a protein (green fluorescent protein) in the cytoplasm: 87 in water, 3.2 times slower there (1997, 10.1016/S0006-3495(97)78835-0)
//   0.1 to 0.4   ribosomes (2016, 10.7554/eLife.10415)
//   0.071        an organelle half a micrometre across, 0.030 one of 1.3 µm: the larger, the slower (2014, 10.1371/journal.pone.0086847)
// What is held: chromatin stays about its place, with jumps of some 0.15 µm (2005, 10.1529/biophysj.105.066670), and what is drawn as
// lying still in the cytoplasm is shaken at random by the cell's motors, more than by heat (2014, 10.1016/j.cell.2014.06.051).
// What is smaller than a protein (an ion) would go faster still: it is given a protein's pace, or it would only flicker.

import * as THREE from "../three.js";
import { quiet } from "./cell_levels.js";
import { Road } from "./cell_road.js";

/** Whether the address asks for it, and by how much it is to be slowed at the cell's own stop: `living=1` leaves that to this file, a larger number is the factor (to try others). */
export function livingAsked(search = globalThis.location?.search) {
  const word = Number(new URLSearchParams(search || "").get("living"));
  return word > 0 ? { slower: word > 1 ? word : SLOWER } : null;
}
/** The road's own mark between the cell and its molecules. */
export const ORGANELLE = "organelle";
/** Whether it is shown for a species: so far for the one the page opens with (`first`, by the scene), where it is tried. */
export const isLiving = (species, first) => Boolean(species?.id) && species.id === first;

/** How many times slower than measured the loose things go, seen from the cell's stop. */
const SLOWER = 500;
/** The loose kinds (`userData.moves` of what a builder drew, or what `kindOf` tells it by): micrometres squared a second, and how far from their place they are at most times, in micrometres. */
export const LOOSE = {
  protein: { pace: 27, spread: 0.34 },
  ion: { pace: 27, spread: 0.3 },
  ribosome: { pace: 0.25, spread: 0.05 },
  vesicle: { pace: 0.071, spread: 0.045 },
};
/** The common sway of what is held: as far as an organelle strays, with its pace, and at the cell's outline this share of it. About one of the page's pixels: so little that its shadows, drawn where it is held, stay with it. */
const HELD = { pace: 0.071, spread: 0.038, edge: 0.3 };
/** The page's pixels to a micrometre at the cell's own stop, in the window the spreads were chosen in. */
const STOP = 29;
/** How long it takes to begin and to come to rest, in milliseconds. */
const COMES = 700;
/** Where a sine's turn begins, for each of the four waves of the sway: over the place, and over the time. */
const BEGINS = [0, 1, 2, 3].map((k) => [1.7 * k + 0.4, 2.1 * k]);

// ------------------------------------------------------------ the walk, on the card and here

// Four slow turns on each axis, as much of each as a walk held to its place has of it (a share x of its pace: x / (1 + x²)), so that the way looks like chance and has no
// direction: the mean of every one is nothing. Where in each turn a thing begins, and a little of how fast it goes, comes from its own place. The numbers are plain
// products and their fractions, which the card and this file work out alike, so that a press asks for a thing where it is drawn.
const SHARES = [0.4, 1.05, 2.6, 6.1], MUCH = (() => { const own = SHARES.map((x) => Math.sqrt(x / (1 + x * x))), all = Math.sqrt(own.reduce((sum, a) => sum + a * a, 0) / 2); return own.map((a) => a / all); })();
const SEEDS = [[[12.9898, 78.233, 37.719], [39.346, 11.135, 83.155], [73.156, 52.235, 9.151]], [[26.651, 47.411, 91.337], [61.217, 34.119, 17.773], [8.317, 95.121, 44.973]], [[53.117, 19.571, 67.133], [15.731, 88.273, 29.417], [97.531, 6.379, 58.219]], [[31.873, 64.727, 21.449], [82.193, 41.957, 71.611], [45.227, 23.683, 86.369]]];
const PACES = [[7.31, 3.17, 5.53], [4.79, 8.23, 2.91], [6.13, 2.37, 9.41], [3.67, 9.77, 6.89]];
const n = (value) => Number(value).toFixed(4), v3 = (list) => `vec3(${list.map(n).join(", ")})`;

// The common sway: standing waves, long ones and a few short ones by which a long thread bends. Each stands where it is and swells and sinks, so nothing runs through the cell; and each moves things level, as the cut is, so that nothing held comes through the cut's clear face. (What lies at the very height of that face, the floor of an opened mitochondrion, stays under it by a hair of depth: `over`.)
const WAVES = [
  { way: [0.42, 0.11, 0.24], move: [0.45, 0, -0.89], much: 0.85, share: 0.9 },
  { way: [-0.23, 0.17, 0.47], move: [0.85, 0, 0.53], much: 0.8, share: 1.7 },
  { way: [0.95, -0.4, -0.55], move: [-0.48, 0, 0.88], much: 0.55, share: 3.1 },
  { way: [-0.8, 0.9, 1.35], move: [0.82, 0, 0.57], much: 0.45, share: 5.3 },
];

const WALK = /* glsl */ `
uniform float uLivClock, uLivLoose, uLivHeld, uLivPace;
uniform vec4 uLivRoom; // half the cell's width across, how far down its floor lies, how many pairs of sides it has (0: round), how much its outline sways
uniform vec2 uLivSides[3];
vec3 livSway(vec3 p) {
  float far = length(p.xz);
  if (uLivRoom.z > 0.5) { far = 0.0; for (int k = 0; k < 3; k++) if (float(k) < uLivRoom.z) far = max(far, abs(dot(p.xz, uLivSides[k]))); }
  float within = 1.0 - smoothstep(0.78, 0.98, max(far / uLivRoom.x, -p.y / uLivRoom.y)), t = uLivClock * uLivPace;
  vec3 sum = vec3(0.0);
${WAVES.map(({ way, move, much, share }, k) => `  sum += ${v3(move.map((x) => x * much))} * sin(dot(p, ${v3(way)}) + ${n(BEGINS[k][0])}) * sin(t * ${n(share)} + ${n(BEGINS[k][1])});`).join("\n")}
  return sum * mix(uLivRoom.w, 1.0, within);
}
#ifdef LIVING_LOOSE
uniform vec3 uLivOwn; // how far, how fast, and how many of the copies are loose
vec3 livWalk(vec3 seed) {
  vec3 sum = vec3(0.0);
  float t = uLivClock * uLivOwn.y;
${SEEDS.map((rows, k) => `  sum += ${n(MUCH[k])} * sin(t * ${n(SHARES[k])} * (0.85 + 0.3 * fract(seed * ${v3(PACES[k])})) + 6.28319 * fract(vec3(${rows.map((row) => `dot(seed, ${v3(row)})`).join(", ")})));`).join("\n")}
  return sum;
}
#endif
`;
const MOVED = /* glsl */ `
if (uLivLoose + uLivHeld > 0.0) {
  vec4 livAt = vec4(transformed, 1.0);
  #ifdef USE_INSTANCING
  livAt = instanceMatrix * livAt;
  #endif
  vec3 livMove = vec3(0.0);
  #ifdef LIVING_LOOSE
    #ifdef USE_INSTANCING
    vec3 livHome = instanceMatrix[3].xyz;
    float livFree = float(gl_InstanceID) < uLivOwn.z ? 1.0 : 0.0;
    livAt = mix(livAt, vec4(livHome, 1.0), livFree); // a loose thing sways whole
    #elif defined(LIVING_DOTS)
    vec3 livHome = position;
    float livFree = 1.0;
    #else
    vec3 livHome = vec3(0.0);
    float livFree = 0.0;
    #endif
    if (livFree > 0.5) livMove = livWalk(livHome) * uLivOwn.x * uLivLoose;
  #endif
  if (uLivHeld > 0.0) livMove += livSway((modelMatrix * livAt).xyz) * uLivHeld;
  mvPosition.xyz += (viewMatrix * vec4(livMove, 0.0)).xyz;
  gl_Position = projectionMatrix * mvPosition;
  #ifdef LIVING_OVER
  if (uLivHeld > 0.0) gl_Position.z -= 3.0e-6 * gl_Position.w; // a few of the least steps of depth there are
  #endif
}
`;

/** Every text of three.js's own vertex shaders that this file writes behind, and what it writes there: all of them, in one place (tests/quality.test.mjs asks that each is still found). */
export const HOOKS = [["#include <common>", WALK], ["#include <project_vertex>", MOVED]];
/** A vertex shader with the motion in it. Where a text is not found it stays as it is, and so does what it draws, and the console says so. */
export function moving(shader, defines = "") {
  const lost = HOOKS.filter(([text]) => !shader.includes(text)).map(([text]) => text);
  if (lost.length) return console.error(`A living cell: nothing to write behind in this shader: ${lost.join(", ")}`), shader;
  return HOOKS.reduce((all, [text, more]) => all.replace(text, () => `${text}\n${more}`), defines + shader);
}

const fract = (x) => x - Math.floor(x), dot = (a, [x, y, z]) => a.x * x + a.y * y + a.z * z;
/** Where a loose thing whose place is `seed` is off it after `clock` seconds, in units of its spread: what the card works out (`livWalk`). */
export function walkOf(seed, clock, pace, out = new THREE.Vector3()) {
  const t = clock * pace, at = [seed.x, seed.y, seed.z];
  const axis = (i) => SEEDS.reduce((sum, rows, k) => sum + MUCH[k] * Math.sin(t * SHARES[k] * (0.85 + 0.3 * fract(at[i] * PACES[k][i])) + 6.28319 * fract(dot(seed, rows[i]))), 0);
  return out.set(axis(0), axis(1), axis(2));
}

/** How far what is held at `p` sways then, before the amount there is of it: what the card works out (`livSway`). */
export function swayOf(p, { uLivClock, uLivPace, uLivRoom: { value: room }, uLivSides: { value: sides } }, out = new THREE.Vector3()) {
  const far = room.z > 0.5 ? Math.max(...sides.slice(0, room.z).map((side) => Math.abs(p.x * side.x + p.z * side.y))) : Math.hypot(p.x, p.z);
  const within = 1 - THREE.MathUtils.smoothstep(Math.max(far / room.x, -p.y / room.y), 0.78, 0.98), t = uLivClock.value * uLivPace.value;
  out.set(0, 0, 0);
  WAVES.forEach(({ way, move, much, share }, k) => {
    const by = much * Math.sin(dot(p, way) + BEGINS[k][0]) * Math.sin(t * share + BEGINS[k][1]);
    out.set(out.x + move[0] * by, out.y + move[1] * by, out.z + move[2] * by);
  });
  return out.multiplyScalar(room.w + (1 - room.w) * within);
}

/** To one figure, for the words: 300, 4,000, 80 million. */
export function roughly(times) {
  const ten = 10 ** Math.floor(Math.log10(Math.max(1, times))), round = Math.round(times / ten) * ten;
  return round >= 1e9 ? `${round / 1e9} billion` : round >= 1e6 ? `${round / 1e6} million` : round.toLocaleString("en-US");
}

/** How many copies of a mesh stand alone, before the first string of ribosomes on one thread: those that follow it, and those on the ER, are held by what they sit on. */
export function standAlone(mesh) {
  const at = (i) => new THREE.Vector3().setFromMatrixPosition((mesh.getMatrixAt(i, AT), AT)), RUN = 5;
  if (!mesh.geometry.boundingSphere) mesh.geometry.computeBoundingSphere();
  const near = 5 * mesh.geometry.boundingSphere.radius;
  for (let i = 0, run = 0, last = null; i < mesh.count; i++) {
    const now = at(i);
    run = last && now.distanceTo(last) < near ? run + 1 : 0;
    if (run === RUN) return i - RUN;
    last = now;
  }
  return mesh.count;
}
const AT = new THREE.Matrix4();

// ------------------------------------------------------------ the living cell

export class Living {
  constructor(lens, { slower }) {
    this.lens = lens;
    this.slower = slower;
    this.wanted = true; // the switch on the page (the Scale card)
    this.much = 0; // how much of it there is, 0 to 1
    this.clock = 0;
    this.says = null; // the words beside the look's switch, whose factor changes on the way in
    this.uniforms = { uLivClock: { value: 0 }, uLivLoose: { value: 0 }, uLivHeld: { value: 0 }, uLivPace: { value: HELD.pace / (slower * HELD.spread ** 2) }, uLivRoom: { value: new THREE.Vector4(1, 1, 0, 1) }, uLivSides: { value: [0, 1, 2].map(() => new THREE.Vector2(1, 0)) } };
    this.drift = { value: 0 }; // the crowd's own drift (core/materials.js), which gives way to this
    this.free = new WeakMap(); // a plain surface, and how many of its copies are loose
    this.knob = null; // where one stands on the road, in the Scale card
    this.laid = null; // the road as it was laid last, and for what window
  }

  /** Whether the page is to stand: by the visitor's own choice, by this device's, or for a still picture. */
  get held() {
    const { stage } = this.lens;
    return !this.wanted || stage.reducedMotion || stage.rig.instant;
  }

  /** Whether it moves now, or is about to. */
  get on() {
    return !this.held && Boolean(this.lens.finery?.row) && quiet(this.lens);
  }

  /** The switch on the page. Off, all that the picture moves by itself stands, and the page comes to rest. */
  set(wanted) {
    this.wanted = wanted;
    this.enter();
    this.lens.onChrome?.();
    this.lens.stage.invalidate();
  }

  /** The view is come to, or left: the look's own drift and shimmer stand with the rest, and no other view is held by it. */
  enter() {
    const { decoration } = this.lens.stage;
    if (this.wanted) decoration.resume("motion");
    else decoration.pause("motion");
  }
  leave() {
    this.lens.stage.decoration.resume("motion");
    this.much = 0;
  }

  /** A step of `real` milliseconds. Returns whether the picture may stand still from here on. */
  step(real) {
    const to = this.on ? 1 : 0, { stage } = this.lens;
    if (stage.reducedMotion || stage.rig.instant) this.much = 0;
    else this.much = to > this.much ? Math.min(1, this.much + real / COMES) : Math.max(0, this.much - real / COMES);
    if (this.much > 0) this.clock += Math.min(real, 100) / 1000;
    return !this.wanted && this.much === 0;
  }

  /** How much nearer than at the cell's own stop, in a window as high as that, the eye is: 1 there, and less the nearer it is; farther off no more than a little. */
  get near() {
    const { stage } = this.lens;
    return Math.min(1.25, ((2 * stage.rig.distance * Math.tan((stage.camera.fov * Math.PI) / 360)) / Math.max(1, stage.height)) * STOP);
  }

  /** How many times slower than measured it is shown now. */
  get times() {
    return this.slower / this.near ** 2;
  }

  /** Before each picture. */
  follow() {
    const { uniforms, near, lens } = this, much = this.much * this.much * (3 - 2 * this.much);
    uniforms.uLivClock.value = this.clock;
    uniforms.uLivLoose.value = much * near;
    uniforms.uLivHeld.value = lens.finery?.gel ? much * near * HELD.spread : 0; // the best level's alone
    this.drift.value = lens.stage.numbers.drift.value * (1 - much);
    if (this.says && this.much > 0 && this.told !== (this.told = this.words())) this.says.textContent = this.told;
  }

  /** The sentence on the page. */
  words() {
    return `The trembling is the picture's choice: measured paces, slowed about ${roughly(this.times)} times.`;
  }

  /** The same as a piece of the page that keeps up with the zoom; null while nothing trembles. */
  note() {
    if (!this.on) return null;
    this.says ??= document.createElement("span");
    this.says.title = "Measured: a protein in the cytoplasm 27 µm²/s (doi 10.1016/S0006-3495(97)78835-0), ribosomes 0.1 to 0.4 (10.7554/eLife.10415), organelles 0.03 to 0.07 (10.1371/journal.pone.0086847). Each is one study: an indication. How far each part strays is the picture's choice, and so is the sway of what is held.";
    this.says.textContent = this.told = this.words();
    return this.says;
  }

  // ------------------------------------------------------------ the road

  /** One road through all the pictures of the species shown (cell_road.js), as the window has them now. */
  road() {
    const { lens } = this, { width, height, insets, cardsLeft } = lens.stage, stops = lens.currentStops, of = [width, height, insets?.right, insets?.bottom, insets?.left, cardsLeft].join();
    if (this.laid?.of !== of || this.laid.stops !== stops) {
      const marks = this.marks.map((stop) => ({ ...lens.stopView(stop), id: stop.id, label: stop.label }));
      this.laid = { of, stops, road: new Road(marks, 1.5 * marks.find(({ id }) => id === "cell").distance) };
    }
    return this.laid.road;
  }

  /** The stops of the road, from the nearest out: the lens's own, and one between the cell and its molecules: the mitochondrion nearest the close-up. */
  get marks() {
    const { lens } = this, stops = lens.currentStops, own = this.organelle();
    return stops.flatMap((stop) => (stop.id === "molecule" && own ? [stop, own] : [stop]));
  }

  organelle() {
    const { lens } = this, stops = lens.currentStops, { u } = lens;
    if (this.found?.stops !== stops) {
      const entity = lens.capabilityByPart.get("mitochondria"), close = stops.find(({ id }) => id === "molecule").target, places = [];
      for (const part of lens.byEntity.get(entity?.id) ?? []) if (part.zone.name === "cell" && part.zone.mode === lens.sizeMode) for (const object of part.group.children) {
        if (object.isGroup) places.push({ at: object.position.clone(), size: 1.95 });
        else if (object.isInstancedMesh && !object.material.userData.look) for (let k = 0; k < object.count; k++) places.push({ at: new THREE.Vector3().setFromMatrixPosition((object.getMatrixAt(k, AT), AT)), size: 1.5 });
      }
      // The nearest, and of those the higher, for the cut opens it.
      const far = ({ at }) => at.distanceTo(close) + 2 * Math.abs(at.y * u - close.y), best = places.length ? places.reduce((one, other) => (far(other) < far(one) ? other : one)) : null;
      const stop = best && { id: ORGANELLE, zone: "cell", label: entity.label, entity, size: [5.5 * best.size * u, 3.7 * best.size * u], target: best.at.multiplyScalar(u), azimuth: 0.52, polar: 0.74 };
      this.found = { stops, stop };
    }
    return this.found.stop;
  }

  // ------------------------------------------------------------ what moves

  /** Fitted to the cell of the size mode shown: how wide it is, and which way its sides face. */
  fit() {
    const { lens } = this, { frame } = lens.cells[lens.sizeMode], { outline } = frame, { u } = lens, { uLivRoom, uLivSides } = this.uniforms, reach = (angle) => outline.point(angle).setY(0).length();
    const angles = Array.from({ length: 360 }, (_, k) => (k * Math.PI) / 180), across = Math.min(...angles.map(reach)), sides = lens.levels.cell.shape.kind === "prism" ? lens.levels.cell.shape.sides : 0;
    const first = outline.point(angles.reduce((best, angle) => (reach(angle) < reach(best) ? angle : best))), turn = Math.atan2(first.z, first.x), pairs = sides % 2 === 0 && sides <= 6 ? sides / 2 : 0;
    uLivRoom.value.set(across * u, Math.abs(frame.base) * u, pairs, HELD.edge);
    uLivSides.value.forEach((way, k) => way.set(Math.cos(turn + (k * Math.PI) / Math.max(1, pairs)), Math.sin(turn + (k * Math.PI) / Math.max(1, pairs))));
  }

  /** Which loose kind a surface is of: what its builder says, else the crowd that drifts by its hue; null for what is held. */
  kindOf(plain) {
    const { moves, jostle, hue } = plain.userData;
    return moves ?? (jostle ? (hue === "bioRibosome" ? "ribosome" : "protein") : null);
  }

  /** The word a surface's shader is told by, beside its own. */
  key(plain) {
    return `living-${this.kindOf(plain) ? (plain.isPointsMaterial ? "dots" : "loose") : plain.userData.over ? "over" : "held"}`;
  }

  /** What a surface's shader is given (`CellFinery.shaded`). */
  into(shader, plain) {
    const kind = LOOSE[this.kindOf(plain)];
    Object.assign(shader.uniforms, this.uniforms);
    if (shader.uniforms.uLookDrift) shader.uniforms.uLookDrift = this.drift;
    if (kind) shader.uniforms.uLivOwn = { value: new THREE.Vector3(kind.spread, kind.pace / (this.slower * kind.spread ** 2), this.free.get(plain) ?? 1e6) };
    shader.vertexShader = moving(shader.vertexShader, kind ? `#define LIVING_LOOSE\n${plain.isPointsMaterial ? "#define LIVING_DOTS\n" : ""}` : plain.userData.over ? "#define LIVING_OVER\n" : "");
  }

  /** One of the things that wear the look: of a crowd with threads in it only those that stand alone are loose, and a press finds each copy where it is drawn, the common sway with it. */
  take({ object, plain }) {
    const name = this.kindOf(plain), kind = LOOSE[name];
    if (!kind || !object.isInstancedMesh || object.userData.trembles) return;
    if (name === "ribosome") this.free.set(plain, standAlone(object));
    const free = this.free.get(plain) ?? Infinity, meet = object.raycast, off = new THREE.Vector3(), home = new THREE.Vector3(), sway = new THREE.Vector3(), { u } = this.lens, { uniforms } = this;
    Object.defineProperty(object.userData, "trembles", { value: true, enumerable: false });
    object.raycast = (raycaster, hits) => {
      const much = this.lens.finery?.row ? uniforms.uLivLoose.value * kind.spread : 0;
      if (!much) return meet.call(object, raycaster, hits);
      const { getMatrixAt } = object, had = object.boundingSphere;
      object.getMatrixAt = (index, matrix) => {
        getMatrixAt.call(object, index, matrix);
        home.setFromMatrixPosition(matrix);
        if (index < free) walkOf(home, uniforms.uLivClock.value, kind.pace / (this.slower * kind.spread ** 2), off).multiplyScalar(much / u);
        else off.set(0, 0, 0);
        if (uniforms.uLivHeld.value) off.addScaledVector(swayOf(home.applyMatrix4(object.matrixWorld), uniforms, sway), uniforms.uLivHeld.value / u);
        matrix.elements[12] += off.x, (matrix.elements[13] += off.y), (matrix.elements[14] += off.z);
      };
      object.boundingSphere = null; // worked out anew round the copies as they are now
      try {
        meet.call(object, raycaster, hits);
      } finally {
        delete object.getMatrixAt;
        object.boundingSphere = had;
      }
    };
  }
}
