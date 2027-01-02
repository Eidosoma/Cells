// A living cell (`living=1` in the address; the human cell is the first): above Standard, what is loose in the cell goes about as heat drives it, by the law of Brownian motion and
// nothing else (cell_walk.js), at the pace measured for a thing like it, in the rooms that the membrane, the organelles and the cut leave it (cell_rooms.js). It is an illustration at measured
// paces, not a run of Cells: the walkers do not push one another, bind nothing, and nothing is made or used up. It is worn with the look (cell_levels.js), only while colour says the kind of part
// and no flux and no saved run shows.
//
// One clock for all of it. At the cell's own stop a second of the page is a fifth of a thousandth of a second in the cell (SLOWER; a thousandth until 30 December 2026). A thing that is seen twice as near is seen to go twice as far, so on the way in the clock
// slows with the square of how much nearer the eye is, as a bar of scale changes with the zoom, and the page says how much time goes by. So a thing goes equally far on the page at every
// scale: a protein some three of the page's pixels in a second, a lipid one or two, a ribosome and an organelle a small part of one.
//
// The paces (PACES), each from one study or a few, and so an indication. Everything not named here stands, for at this clock it would move less than a pixel in a second: the organelles (0.03 to
// 0.07 µm²/s for grains of 1.3 to 0.5 µm: 2014, 10.1371/journal.pone.0086847), the chromatin, the ER, the Golgi, channels and pumps, machines, and the ribosomes on a thread or on the ER.

import * as THREE from "../three.js";
import { shadersOf } from "../core/making.js";
import { quiet } from "./cell_levels.js";
import { Field } from "./cell_field.js";
import { Pace, Road } from "./cell_road.js";
import { Cytoplasm, betweenCells, cleft, gapsRoom } from "./cell_rooms.js";
import { BETWEEN, Near } from "./cell_near.js";
import { Alone, Crowd, GateWalkers, LONG, LaneWalkers, Trail, UprightWalkers, WATCHED, Walkers, chanceOf, clearOf, seen } from "./cell_walk.js";
import { CUT, enlargementOf } from "./cell_layout.js";
import { seeded } from "./parts/geometry.js";

/** Whether the address asks for it, and by how much its time is slowed at the cell's own stop: `living=1` leaves that to this file, a larger number is the factor (to try others). `shutter`: for how many seconds what is shown is smoothed. */
export function livingAsked(search = globalThis.location?.search) {
  const words = new URLSearchParams(search || ""), word = Number(words.get("living")), shutter = words.get("shutter");
  return word > 0 ? { slower: word > 1 ? Math.max(word, SPEEDS.at(-1).slower) : SLOWER, shutter: shutter === null ? null : Math.max(0, Number(shutter) || 0) } : null;
}
/** Whether the page's canvas is to keep its picture, so that a living cell that is looked at from one place is drawn only where something moved (core/partly.js): `partly=0` in the address has all of it drawn each time. */
export const keepsPicture = (search = globalThis.location?.search) => livingAsked(search) !== null && new URLSearchParams(search || "").get("partly") !== "0";
/** The road's own mark between the cell and its molecules. */
export const ORGANELLE = "organelle";
/** How many times slower than in the cell time goes, seen from the cell's stop: a second is 200 microseconds in the cell in a window of 1440 by 900. Five times slower than at first (30 December 2026, the owner's choice of the two). */
const SLOWER = 5000;
/**
 * The speeds to choose from on the page, each by how many times slower than in the cell time goes: four times slower is half as far, for a way grows with the square root of the time. They
 * are evenly apart, each a little over twice as far as the one before. At every one of them the walk holds (31 December 2026, the human cell, 15 to 60 pictures a second): against finer steps all kinds go as far to
 * within some 3 % at the stops, also while the eye is on its way, and none goes through a sheet (between the stops the proteins close by the membrane go less far: `docs/FLUX_AND_LOOK.md`). Faster ones were not tried and are not offered: at the
 * fastest fuel leaps some 3 px from picture to picture, one in a hundred 11.
 */
export const SPEEDS = [{ slower: 20000, word: "slow" }, { slower: SLOWER, word: "normal" }, { slower: 1000, word: "fast" }, { slower: 200, word: "faster" }, { slower: 40, word: "fastest" }];
/** What is shown is where a thing was over about so long, in seconds, as a camera's open shutter sees it: what trembles too fast to be followed is smoothed, and no way is made shorter. */
const SHUTTER = 0.25;
/** So it is down to 1,000 times slowed. At the faster speeds it is shorter, a tenth of a second at the fastest: what is loose is to be seen to be quicker, and what is shown not to lag so far behind that it leads through what a thing went round. */
export const shutterOf = (slower) => SHUTTER * Math.min(1, (slower / 1000) ** 0.285);
/** The page's pixels to a micrometre at the cell's own stop. */
const STOP = 29;
/** The longest time that goes by in one picture, in milliseconds: a page that was hidden goes on where it was. */
const MOST = 500;

/**
 * How fast the loose kinds go: D, in square micrometres a second, at 37 °C where the study gives it. Each paper's class (schema/SPECIES.md) as its record in PubMed Central gave it on 29 December 2026;
 * a value whose paper is not openly licensed sets how a thing moves and is not shown on the page, which names the paper alone (SOURCES).
 *   protein   green fluorescent protein in the cytoplasm of a mammal's cell, 87 in water and 3.2 times less there (1997, 10.1016/S0006-3495(97)78835-0; no licence stated)
 *   atp       464 in water at 40 °C (1996, 10.1016/0304-4165(96)00053-0; closed), and half its pace in water in a muscle cell (1969, 10.1126/science.166.3910.1297; closed)
 *   ion       sodium between the cells of a living rat's brain (2005, 10.1002/mrm.20444; closed)
 *   inside    a small ion in a cell: half of sodium's 1,900 in water (the muscle cell's study and the one before; closed)
 *   water     28 % of its 3,000: water in a living rat's brain, most of which is in cells (2005, the same; closed)
 *   signal    a small protein outside the cells: as in water, 87 (1997, as the protein; no licence stated)
 *   ribosome  0.1 to 0.4 (2016, 10.7554/eLife.10415; CC BY 4.0, permissive)
 *   lipid     within the small fields of a rat cell's membrane, some 230 nm wide (2002, 10.1083/jcb.200202050; CC BY-NC-SA 4.0, non-commercial)
 *   vesicle   one of 50 nm in a nerve's ending, over short ways (2016, 10.7554/eLife.15133; CC BY 4.0, permissive): no figure was found for a cell like this one
 */
export const PACES = { protein: 27, atp: 230, ion: 1150, inside: 950, water: 840, signal: 87, ribosome: 0.25, vesicle: 0.06, lipid: 5.4 };
/**
 * The same in a cell `kept` as its species' file says (schema/SPECIES_SHAPES.md). Those figures are of warm cells; in one kept cooler all goes slower, for water is thicker there and heat drives
 * less: worked out from how thick water is at each warmth, not measured.
 */
const thickness = (kelvin) => 10 ** (247.8 / (kelvin - 140)); // of water, but for a factor: within 1 % of its measured one from 0 to 100 °C
export function pacesOf({ celsius = 37 } = {}) {
  const kelvin = celsius + 273.15, slower = (kelvin / 310.15) * (thickness(310.15) / thickness(kelvin));
  return Object.fromEntries(Object.entries(PACES).map(([kind, pace]) => [kind, pace * slower]));
}
/** How fast a round thing turns that goes at `pace`, in radians squared a second: heat turns it as it moves it, by a law in its radius alone (3 D / 4 r², for a ball in a thin liquid). Worked out, not measured. */
export const turnsOf = (pace, radius) => (3 * pace) / (4 * radius * radius);
/** How long a step of the fuel may be, in the cell's own units, for it to go as far as in finer ones: in the schematic picture the ways between the organelles are narrower for it. */
export const FUEL_STEP = { schematic: 0.08, real: 0.2 };
/** A ribosome's own radius, whatever it is enlarged to, in micrometres. */
const RIBOSOME = 0.0125;

/** A length in words, from micrometres: "0.42 µm", "38 nm", to two figures. */
export function lengthWords(long) {
  const [size, unit] = long < 0.0995 ? [1000 * long, "nm"] : [long, "µm"];
  return size < 0.0995 ? "less than 0.1 nm" : `${twoFigures(size)} ${unit}`;
}
/** To two figures, a nought at the end with them: 1.0, 14, 260. */
const twoFigures = (x) => (x < 9.95 ? x.toPrecision(2) : Number(x.toPrecision(2)).toLocaleString("en-US"));
/** A time in words: "2 milliseconds", "250 microseconds", "1 nanosecond". To one figure, or to two where one would be off by more than a tenth, or where they are asked for (`fine`). */
export function timeWords(seconds, fine = false) {
  let units = [["second", 1], ["millisecond", 1e-3], ["microsecond", 1e-6], ["nanosecond", 1e-9], ["picosecond", 1e-12]], [name, size] = units.find(([, one]) => seconds >= (fine ? 0.995 : 0.95) * one) ?? units.at(-1), count = seconds / size;
  const ten = 10 ** Math.floor(Math.log10(Math.max(count, 1e-9))), one = Number((Math.round(count / ten) * ten).toPrecision(1)), round = Math.abs(one - count) > 0.1 * count ? Number(count.toPrecision(2)) : one;
  if (fine) return `${twoFigures(count)} ${name}s`;
  return `${round < 1000 ? round : round.toLocaleString("en-US")} ${name}${round === 1 ? "" : "s"}`;
}

/** How many copies of a mesh stand alone, before the first string of ribosomes on one thread: those that follow it, and those on the ER, are held by what they sit on. */
export function standAlone(mesh) {
  const at = (i) => new THREE.Vector3().setFromMatrixPosition((mesh.getMatrixAt(i, M), M)), RUN = 5;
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
const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), P = new THREE.Vector3();
const clamp = (x, a, b) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

// ------------------------------------------------------------ a crowd, as it is drawn

/**
 * Every place of a mesh's copies or of some dots stays within `reach` of the middle: a press and the camera's own look at what it sees go by its sphere, without its being worked out anew.
 * The sphere keeps its own centre and only grows: see-through things are drawn in the order of these centres, and that order is not to change.
 */
export function within(object, reach) {
  const has = object.isPoints ? object.geometry : object;
  if (!has.boundingSphere) has.computeBoundingSphere();
  const { boundingSphere: ball } = has;
  ball.radius = Math.max(ball.radius, reach + ball.center.length());
}

/** Whether anything of a crowd is in the picture: its zone is, and where it is drawn as dots some are left and can be seen on this screen (`cutDots`, cell_dress.js). */
const isSeen = ({ zone, object }) => zone.fade > 0.01 && (!object || (object.geometry.drawRange.count !== 0 && object.material.visible));

class Dots extends Crowd {
  constructor(walkers, object, reach, place = null) {
    super(walkers);
    Object.assign(this, { object, place, had: object.geometry.attributes.position.array.slice(), from: 0 });
    within(object, reach);
  }

  /** Dots that begin at the `from`th of the object's. */
  starting(from) {
    this.from = from;
    return this;
  }

  /** One of them drawn somewhere, in the cell's frame. */
  put(k, spot) {
    const { array } = Object.assign(this.object.geometry.attributes.position, { needsUpdate: true });
    array.set(spot, 3 * (this.from + k));
  }

  drawn(k) {
    const { object: { visible, geometry: { drawRange } }, from } = this;
    return visible && from + k < drawRange.count;
  }

  write() {
    const { shown, place, from, object } = this, spots = object.geometry.attributes.position, { array } = spots;
    if (!place) array.set(shown, 3 * from);
    else for (let i = 0; i < shown.length; i += 3) place(shown[i], shown[i + 1], shown[i + 2], array, 3 * from + i);
    spots.needsUpdate = true;
  }

  home() {
    super.home();
    const spots = this.object.geometry.attributes.position;
    spots.array.set(this.had);
    spots.needsUpdate = true;
  }
}

class Copies extends Crowd {
  constructor(walkers, objects, reach) {
    super(walkers);
    Object.assign(this, { objects, had: objects.map(({ instanceMatrix }) => instanceMatrix.array.slice()) });
    for (const object of objects) within(object, reach);
  }

  write() {
    const { shown, turned: turn, walkers: { count }, had } = this;
    for (const [n, { instanceMatrix }] of this.objects.entries()) {
      const { array } = instanceMatrix, base = had[n];
      for (let k = 0; k < count; k++) {
        const a = 16 * k, i = 3 * k;
        if (turn) {
          M.fromArray(base, a).setPosition(0, 0, 0).premultiply(R.makeRotationFromQuaternion(Q.fromArray(turn, 4 * k))).toArray(array, a);
        }
        array[a + 12] = shown[i];
        array[a + 13] = shown[i + 1];
        array[a + 14] = shown[i + 2];
      }
      instanceMatrix.needsUpdate = true;
    }
  }

  put(k, spot) {
    for (const { instanceMatrix } of this.objects) instanceMatrix.array.set(spot, 16 * k + 12), (instanceMatrix.needsUpdate = true);
  }

  half(k, u) {
    const [{ geometry, instanceMatrix: { array } }] = this.objects, i = 16 * k;
    if (!geometry.boundingSphere) geometry.computeBoundingSphere();
    return u * geometry.boundingSphere.radius * Math.hypot(array[i], array[i + 1], array[i + 2]);
  }

  home() {
    super.home();
    for (const [n, { instanceMatrix }] of this.objects.entries()) instanceMatrix.array.set(this.had[n]), (instanceMatrix.needsUpdate = true);
  }
}
const R = new THREE.Matrix4();

/** What passes a gate: water at its corner, ions at the close-up's channel. `at(way)` is a place on the way, `side` the way to its side; `size(way)` how large it is drawn there. */
class Passing extends Crowd {
  constructor(walkers, { objects, at, side, rise, size = null }) {
    super(walkers);
    Object.assign(this, { objects, at, side, rise, size });
  }

  /** From the way through the gate, and where to its sides, to the cell's frame. */
  place(way, aside, up, into, i) {
    const { at, side, rise, walkers } = this, wide = walkers.width(way), spot = P.copy(at(way)).addScaledVector(side, wide * aside);
    spot.y += rise * wide * up;
    spot.toArray(into, i);
  }

  write() {
    const { shown, objects, size } = this;
    objects.forEach((object, k) => {
      object.position.fromArray(this.spot(k));
      object.visible = true;
      if (size) object.scale.setScalar(size(shown[3 * k]));
    });
  }

  /** One of them somewhere on the way through, told as they are. */
  put(k, own) {
    this.shown.set(own, 3 * k);
    this.write();
  }

  /** One that left at an end is one that comes in at the other. */
  rejoin(k, own) {
    const { walkers: { ends: [from, to] } } = this;
    super.rejoin(k, own[0] <= from ? [to, 0, 0] : own[0] >= to ? [from, 0, 0] : own);
  }

  half(k, u) {
    const { geometry, scale } = this.objects[k];
    if (!geometry.boundingSphere) geometry.computeBoundingSphere();
    return u * geometry.boundingSphere.radius * scale.x;
  }
}

/** Signals set free at one place, and taken up where the picture of them ends: then each begins anew. */
class Signals extends Crowd {
  constructor(walkers, objects, source, end) {
    super(walkers);
    Object.assign(this, { objects, source, end, age: new Float64Array(objects.length).fill(10) });
  }

  step(dt, real, shutter) {
    this.walkers.step(dt);
    const { walkers: { at, own, room, held }, shown, source, end, age } = this;
    for (let k = 0; k < age.length; k++) {
      age[k] += real;
      if (k === held) continue; // somebody follows it: it is not taken up
      if (own[k] === 0) own[k] = room.at(source.x, source.y, source.z); // drawn in a neighbour's wall in the still picture: it begins anew
      else if (Math.hypot(at[3 * k] - source.x, at[3 * k + 1] - source.y, at[3 * k + 2] - source.z) < end) continue;
      source.toArray(at, 3 * k);
      source.toArray(shown, 3 * k);
      age[k] = 0;
    }
    seen(shown, at, real, shutter);
    this.write();
    this.wrote = true;
  }

  write() {
    const { shown, objects, source, end, age } = this;
    objects.forEach((object, k) => {
      object.position.fromArray(shown, 3 * k);
      object.visible = true;
      object.scale.setScalar(Math.max(0.01, 1.1 * smooth(0, 0.35 * end, end - object.position.distanceTo(source)) * smooth(0, 0.5, age[k])));
    });
  }

  put(k, spot) {
    this.objects[k].position.fromArray(spot);
    this.objects[k].scale.setScalar(1.1);
  }

  drawn(k) {
    return this.objects[k].scale.x > 0.3;
  }

  half(k, u) {
    return Passing.prototype.half.call(this, k, u);
  }
}

/** After so many pictures at rest it is looked at anew which of the next crowd are in the window. */
const AGAIN = 8;
/** A crowd so large that of it only what is seen goes on. */
const isLarge = ({ walkers }) => walkers.constructor === Walkers && walkers.count >= 1000;
/** Which of a crowd are in a window or not far out of it. The rest of them stand after these in the same list (`Crowd.away`). */
function inWindow({ walkers, place, balls }, { u, eye, way, wide, more }) {
  const { at, count } = walkers, sees = (walkers.sight ??= new Int32Array(count)), own = balls && place, spot = [0, 0, 0];
  let n = 0, out = count;
  for (let k = 0, i = 0; k < count; k++, i += 3) {
    if (own) place(at[i], at[i + 1], at[i + 2], spot, 0);
    else spot[0] = at[i], spot[1] = at[i + 1], spot[2] = at[i + 2];
    const x = spot[0] * u - eye.x, y = spot[1] * u - eye.y, z = spot[2] * u - eye.z, far = x * way.x + y * way.y + z * way.z;
    if (far > 0 && x * x + y * y + z * z - far * far < (wide * far + more) ** 2) sees[n++] = k;
    else sees[--out] = k;
  }
  return sees.subarray(0, n);
}

// ------------------------------------------------------------ one of them, followed

/** How a place of the cell's frame is seen, by the camera as it drew last: a function that writes x and y on the page, in its pixels, and how far before the eye it is (not above nothing: behind it). `scale`: the pixels to a micrometre at a micrometre from the eye. */
function eyeOf({ camera, width, height }, u) {
  const [a, b, , d, e, f, , g, h, i, , j, k, l, , m] = E.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
  const see = (x, y, z, into) => {
    const w = u * (d * x + g * y + j * z) + m;
    into[0] = 0.5 * width * (1 + (u * (a * x + e * y + h * z) + k) / w);
    into[1] = 0.5 * height * (1 - (u * (b * x + f * y + i * z) + l) / w);
    into[2] = w;
    return into;
  };
  return Object.assign(see, { scale: 0.5 * height * camera.projectionMatrix.elements[5] });
}
const E = new THREE.Matrix4();
/** How large a dot is on the page, half across; and from how large on a thing is met where it is seen, whatever lies behind it, and beside itself by a finger (`meets`). */
const DOT = 1.2, SEEN = 2, LARGER = 3;
/** What is less than so opaque is seen through. */
const CLEAR = 0.5;
/** The line of its way: a place every so many seconds of the page, at the fast speeds as much oftener as makes it no more angular, and in a long picture as in so many short ones; drawn in so many stretches, each paler and thinner the older it is; from so wide to so wide, in a pale edge, and over the thing itself as a trace. */
const EVERY = 0.05, PICTURE = 1 / 60, STRETCHES = 24, WIDE = [1.5, 3.4], RIM = 1, TRACE = 1.2;
/** Where something of the cell stands before it, the line is one of dots, so wide and so far apart. That is asked anew of so many places a picture, once the eye has gone so far, of its distance. */
const DOTS = [0.01, 5], DOTTED = 1.8, ASKED = 96, MOVED = 0.02;
/**
 * For how many milliseconds the membranes' shimmer may stand while only what is loose is drawn anew (core/partly.js): the longest after which its next step still changes no colour by more than 4 of 255.
 * By the molecules to scale little of the picture shimmers, and that slowly; Film shows more of it than High. At Standard the membranes gleam: there from one picture to the next a colour already changes by up to some 60, so none is left standing.
 * Measured on 31 December 2026 at the stops, between them and turned.
 */
const SHIMMER = { molecules: { standard: 0, high: 250, film: 100 }, elsewhere: { standard: 0, high: 100, film: 80 } };
/** Its canvas: so much beyond the middle of its line and of its ring, for their own breadth; and as large as that asks, in steps of so many pixels. */
const AROUND = 9, SHEET = 128;
/** The eye that goes with it comes to it in about so many seconds, without swinging past. */
const SOFTLY = 0.85;
/** Its words change so often, in seconds of the page. */
const TOLD = 0.25;

/**
 * One loose thing that was pressed. It goes by itself from then on (cell_walk.js, `Alone`), in every picture, by the same law at the same pace as the rest, and only the cell's walls turn it back; what its crowd draws
 * of it stands where it is. Its way is drawn over the picture, on a canvas under the names: where it was seen, evenly in time, the newest strongest; and in dots where the cell, or what stands in it, is before it
 * (cell_rooms.js, `hides`), so that no way seems to lead through what it goes behind.
 */
class Marked {
  constructor(living, { crowd, k }, zone) {
    const { walkers } = crowd, { pace } = walkers, { room, reach, before = null } = crowd.alone(k), seed = 7001 + 7919 * (living.pressed = (living.pressed ?? 0) + 1) + k;
    // One at a gate is told along the way through it, as its crowd is; any other in the cell's own frame.
    this.gate = crowd instanceof Passing;
    const place = this.gate ? walkers.at.slice(3 * k, 3 * k + 3) : crowd.spot(k, [0, 0, 0], walkers.at);
    Object.assign(this, { living, lens: living.lens, crowd, k, zone, before, id: crowd.part, fresh: true, led: null, since: 0, unsaid: 0 });
    this.walker = this.gate ? new GateWalkers(place, { pace, reach, seed, ends: walkers.ends, width: walkers.width, alone: true }) : new Alone(place, { pace, reach, seed, room });
    this.walker.own ??= Int32Array.of(1);
    this.shown = this.gate ? Float64Array.from(crowd.shown.slice(3 * k, 3 * k + 3)) : Float64Array.from(crowd.spot(k));
    this.stood = this.shown.slice(); // as it is drawn
    this.trail = new Trail();
    this.hidden = new Uint8Array(this.trail.most + 1);
    this.start = this.spot([0, 0, 0]);
    this.trail.add(this.start, 0);
    // In the schematic close-up its ions go through a channel drawn too large: their way is as many times too long, and their time too long by the square of that.
    this.larger = this.gate && living.lens.sizeMode === "schematic" ? enlargementOf("schematic", living.lens.u) : 1;
    walkers.held = k;
    this.draws = () => this.draw();
    this.lens.stage.afterRender.add(this.draws);
    this.lens.stage.invalidate();
  }

  /** Where it is seen, in the cell's frame. */
  spot(into = SPOT_) {
    const { shown } = this;
    if (this.gate) this.crowd.place(shown[0], shown[1], shown[2], into, 0);
    else for (let d = 0; d < 3; d++) into[d] = shown[d];
    return into;
  }

  /** `dt` seconds go by in the cell, `page` on the page: always all of them, whatever of its crowd is drawn. */
  step(dt, page, least = 0) {
    const { walker, crowd, k, living } = this;
    if (page > 0) walker.watched = (WATCHED * dt) / page;
    const parts = Math.max(1, Math.ceil(page / PICTURE - 0.5)), every = EVERY * Math.min(1, living.shutter / SHUTTER) ** 2;
    for (let n = 0; n < parts; n++) {
      this.before?.(walker, dt / parts);
      if (this.gate) walker.step(dt / parts, 0, 1, Infinity);
      else walker.step(dt / parts);
      seen(this.shown, walker.at, page / parts, living.shutter);
      if (living.shutter < LONG && walker.room && !walker.gone) clearOf(this.shown, walker.at, 0, walker.own[0], walker.room);
      if ((this.since += page / parts) < every || (walker.gone && this.ended)) continue;
      this.since = 0;
      this.ended = walker.gone && Math.hypot(...this.shown.map((x, d) => x - walker.at[d])) < 1e-3 * walker.reach; // what is seen comes to where it left, and no more is told of it
      this.trail.add(this.spot(), walker.time);
    }
    // Drawn where it is once its crowd was written anew, or it has gone so far that one sees it: each time the whole crowd goes to the card, and a slow one is written seldom.
    if (this.gate || crowd.wrote || !(Math.hypot(...this.shown.map((x, d) => x - this.stood[d])) < least)) this.stood.set(this.shown), crowd.put(k, this.shown);
    crowd.wrote = false;
    if ((this.unsaid += page) >= TOLD) this.tell();
  }

  end() {
    const { crowd, k, shown } = this;
    this.led = null;
    this.lens.stage.afterRender.delete(this.draws);
    this.canvas?.remove();
    this.said?.remove();
    crowd.rejoin(k, crowd.own ? crowd.own(shown) : shown);
    this.lens.stage.invalidate();
  }

  // ---------------------------------------- its words

  /** How far it is from where it was pressed, and how much time has gone by in the cell: this one's own, and nothing of its kind. Each on a line of its own, so that the card does not move under them. */
  words() {
    const { walker, start, larger, living, lens } = this, [x, y, z] = this.spot(), way = (Math.hypot(x - start[0], y - start[1], z - start[2]) * lens.u) / larger;
    const now = walker.time > 0 ? `${lengthWords(way)} from where you pressed it,\n${timeWords(walker.time / larger ** 2, true)} later in the cell.` : "Where it goes from here is drawn as a line.";
    const size = Number(enlargementOf(lens.sizeMode, lens.u).toPrecision(1));
    return [now, larger > 1 ? `The channel is drawn some ${size} times too large; these are its true way and time.` : living.close ? `That is by the cell's own measure; the channel here is drawn some ${size} times too large.` : "", walker.gone ? "There the picture ends, and its way with it." : ""].filter(Boolean).join("\n");
  }

  /** The first thing its part's card says: the button to go with it, its words, and what the Scale card has of the motion, which is away while a card is open: its switch and its speed. */
  element() {
    if (!this.said) {
      const { living, lens } = this, button = (onclick) => Object.assign(document.createElement("button"), { type: "button", className: "pill-button pill-small", onclick });
      this.line = Object.assign(document.createElement("p"), { title: "Its way is drawn in dots where something in the cell stands before it." });
      this.button = button(() => (this.led ? this.stay() : this.go()));
      this.motion = button(() => living.set(!living.wanted));
      this.motion.setAttribute("aria-label", "Motion");
      this.pace = new Pace(lens);
      this.said = Object.assign(document.createElement("div"), { className: "trail-said" });
      this.said.append(this.button, this.motion, this.line, this.pace.element);
      this.pace.tell();
    }
    this.tell();
    return this.said;
  }

  tell() {
    this.unsaid = 0;
    if (!this.said) return;
    const { living: { wanted } } = this, words = this.words(), does = this.led ? "Stay here" : "Go with it", moves = `Motion: ${wanted ? "on" : "off"}`;
    if (this.line.textContent !== words) this.line.textContent = words;
    if (this.button.textContent !== does) (this.button.textContent = does), this.button.setAttribute("aria-pressed", String(Boolean(this.led)));
    if (this.motion.textContent !== moves) Object.assign(this.motion, { textContent: moves, title: wanted ? "Let the picture stand still" : "Let the cell move" }).setAttribute("aria-pressed", String(wanted));
  }

  // ---------------------------------------- the eye that goes with it

  /** Go with it. Far out of the window it is flown to first. */
  go() {
    const { lens: { stage, u } } = this, { rig } = stage, spot = new THREE.Vector3(...this.spot()).multiplyScalar(u);
    rig.velocity.azimuth = rig.velocity.polar = 0;
    rig.goal = null;
    this.led = { speed: new THREE.Vector3(), flight: null, stood: null };
    this.living.eased = true;
    if (spot.distanceTo(rig.target) > 3 * rig.distance) {
      rig.flyTo({ target: spot }, 1300);
      this.led.flight = rig.flight;
    } else rig.flight = null;
    this.led.stood = this.stands();
    this.tell();
    stage.invalidate();
  }

  /** The eye stays where it is from now on. Returns whether it went with it. */
  stay() {
    if (!this.led) return false;
    this.led = null;
    this.tell();
    return true;
  }

  /** How the camera stands. */
  stands() {
    const { target, distance, azimuth, polar } = this.lens.stage.rig;
    return [target.x, target.y, target.z, distance, azimuth, polar];
  }

  /**
   * A level, or a picture the visitor asked for, is on its way or fades in: it comes only to a picture whose camera rests (core/stage.js, `watchLevel`), and with an eye that follows for minutes it would never
   * come. So the eye stands for it.
   */
  get levelComes() {
    const { waiting, asked, warming, cover, quality, level, levels } = this.lens.stage;
    return Boolean(waiting || asked || warming || cover) || (quality?.choice === "auto" && level === "standard" && Boolean(levels && quality.wondering));
  }

  /** The eye goes after it, as if on a soft spring, until a hand moves it any other way. Returns whether it is still on its way. */
  follow(page) {
    const { led, lens: { stage, u } } = this, { rig } = stage;
    if (!led) return false;
    if (led.flight) {
      if (rig.flight === led.flight) return true;
      const there = led.flight.elapsed >= led.flight.duration;
      led.flight = null;
      led.stood = this.stands();
      if (!there) return this.stay() && false;
    }
    if (rig.flight || rig.goal !== null || this.stands().some((x, n) => x !== led.stood[n])) return this.stay() && false;
    if (this.levelComes) return led.speed.set(0, 0, 0), true;
    const w = 2 / SOFTLY, left = Math.exp(-w * page), goal = P.fromArray(this.spot()).multiplyScalar(u);
    for (const axis of ["x", "y", "z"]) {
      const off = rig.target[axis] - goal[axis], kick = (led.speed[axis] + w * off) * page;
      led.speed[axis] = (led.speed[axis] - w * kick) * left;
      rig.target[axis] = goal[axis] + (off + kick) * left;
    }
    rig.apply();
    led.stood = this.stands();
    return led.speed.length() > 1e-4 * rig.distance;
  }

  // ---------------------------------------- its line

  /** The colours of its line: its own hue, deep enough to stand out on what is pale and among its like, in a white edge, which stands out on what is dark. */
  inks() {
    const { crowd, lens } = this, object = crowd.object ?? crowd.objects?.[0], own = crowd.balls ? crowd.balls.uniforms.uColour.value : (lens.finery?.plainOf(object) ?? object.material).color;
    own.getHSL(HSL, THREE.SRGBColorSpace);
    return { core: `#${TONE.setHSL(HSL.h, Math.min(1, 1.3 * HSL.s), Math.min(0.42, HSL.l), THREE.SRGBColorSpace).getHexString()}`, body: `#${own.getHexString()}`, edge: "#fff" };
  }

  /** Its canvas, under the names, over that much of the picture as is drawn on, for all of it is made anew with each picture: from `least` to `most`, in the page's pixels. Null where none of that is in the window. */
  pen(least, most) {
    const { stage } = this.lens, dense = Math.min(2, globalThis.devicePixelRatio || 1), all = [stage.width, stage.height];
    const near = least.map((x) => Math.max(0, Math.floor(x))), needs = most.map((x, d) => Math.min(all[d], Math.ceil(x)) - near[d]);
    if (!(Math.min(...needs) > 0)) return this.canvas?.remove(), null;
    const canvas = (this.canvas ??= Object.assign(document.createElement("canvas"), { className: "trail", ariaHidden: "true" })), holder = stage.canvas.parentNode;
    if (canvas.parentNode !== holder) holder.insertBefore(canvas, holder.querySelector(".labels"));
    // Its size goes in steps, and is let go of only where it is much too large.
    const size = needs.map((x, d) => (this.sheet?.[d] >= x && this.sheet[d] <= Math.min(all[d], 2 * x + SHEET) ? this.sheet[d] : Math.min(all[d], SHEET * Math.ceil(x / SHEET)))), from = near.map((x, d) => Math.min(x, all[d] - size[d]));
    if (this.dense !== dense || size.some((x, d) => x !== this.sheet?.[d])) {
      Object.assign(this, { sheet: size, dense });
      Object.assign(canvas, { width: Math.round(size[0] * dense), height: Math.round(size[1] * dense) });
      Object.assign(canvas.style, { width: `${size[0]}px`, height: `${size[1]}px` });
    }
    canvas.style.transform = `translate(${from[0]}px, ${from[1]}px)`;
    const pen = canvas.getContext("2d");
    pen?.setTransform(dense, 0, 0, dense, -from[0] * dense, -from[1] * dense);
    pen?.clearRect(from[0], from[1], ...size);
    return pen;
  }

  /** Which places of its way the cell itself hides from the eye (`hidden`): that of where it is now each time, and the rest a few at a time whenever the eye has moved. */
  look(many) {
    const { trail, hidden, living, lens: { stage, u } } = this, { rooms } = living.roaming ?? {}, { position } = stage.camera;
    if (!rooms || this.gate) return;
    const eye = position.toArray().map((x) => x / u), ask = (n, at) => (hidden[n] = rooms.hides(at, eye) ? 1 : 0);
    if (!this.from || this.from.distanceTo(position) > MOVED * stage.rig.distance) (this.from = position.clone()), (this.unasked = many);
    for (let n = 0; n < ASKED && this.unasked > 0; n++) ask((this.unasked -= 1), trail.at.subarray(3 * this.unasked, 3 * this.unasked + 3));
    if (many > 1) ask(many - 1, trail.at.subarray(3 * many - 3, 3 * many));
    ask(many, this.spot());
    if (this.unasked > 0) stage.invalidate();
  }

  /** After each picture. */
  draw() {
    const { crowd, k, trail, lens, zone } = this, { u } = lens, fade = zone.fade * (lens.pictureWeight ?? 1);
    if (!(fade > 0.02)) return void this.canvas?.remove();
    const eye = eyeOf(lens.stage, u), { core, body, edge } = this.inks(), many = trail.count, at = (this.on ??= new Float32Array(3 * (trail.most + 1))), one = [0, 0, 0];
    for (let n = 0; n < many; n++) at.set(eye(trail.at[3 * n], trail.at[3 * n + 1], trail.at[3 * n + 2], one), 3 * n);
    const [x, y, w] = eye(...this.spot(), one);
    at.set(one, 3 * many);
    const there = crowd.zone.fade > 0.3 && crowd.drawn(k) && isSeen(crowd), size = crowd.half(k, u) * (eye.scale / w), round = Math.max(there ? DOT : 3, size), least = [Infinity, Infinity], most = [-Infinity, -Infinity];
    for (let n = 0, i = 0; n <= many; n++, i += 3) if (at[i + 2] > 0) for (let d = 0; d < 2; d++) {
      const wide = n < many ? AROUND : Math.max(7, round) + AROUND;
      least[d] = Math.min(least[d], at[i + d] - wide);
      most[d] = Math.max(most[d], at[i + d] + wide);
    }
    const pen = this.pen(least, most);
    if (!pen) return;
    this.look(many);
    const { hidden } = this, behind = hidden[many] === 1;
    pen.lineJoin = pen.lineCap = "round";
    const stroke = (wide, colour, much, dots = 0) => {
      pen.strokeStyle = colour;
      pen.setLineDash(dots ? DOTS : []);
      for (let g = 0; g < STRETCHES; g++) {
        const from = Math.floor((g * many) / STRETCHES), to = Math.floor(((g + 1) * many) / STRETCHES), young = ((g + 1) / STRETCHES) ** 1.4;
        if (to <= from) continue;
        pen.beginPath();
        for (let n = from + 1, draws = false; n <= to; n++) {
          if (hidden[n] !== dots || !(at[3 * n - 1] > 0 && at[3 * n + 2] > 0)) draws = false; // of the other kind, or behind the eye
          else {
            if (!draws) pen.moveTo(at[3 * n - 3], at[3 * n - 2]);
            pen.lineTo(at[3 * n], at[3 * n + 1]);
            draws = true;
          }
        }
        pen.lineWidth = wide === null ? TRACE : dots ? DOTTED + wide : WIDE[0] + (WIDE[1] - WIDE[0]) * young + wide;
        pen.globalAlpha = (0.55 + 0.45 * young) * much * fade;
        pen.stroke();
      }
    };
    stroke(2 * RIM, edge, 0.6, 1);
    stroke(0, core, 0.9, 1);
    stroke(2 * RIM, edge, 0.85);
    stroke(0, core, 1);
    if (!(w > 0)) return;
    const dot = (radius) => (pen.beginPath(), pen.arc(x, y, radius, 0, 7));
    // It is not covered by its own line: a large one bears its way as a thin trace. And where the picture draws its like no more, or other things in their place, it is drawn here.
    if (there && !behind) {
      pen.save();
      dot(round + 1);
      pen.clip();
      pen.clearRect(0, 0, lens.stage.width, lens.stage.height);
      if (round >= 8) stroke(null, core, 0.8);
      pen.restore();
    }
    pen.globalAlpha = fade * (behind ? 0.6 : 1);
    if (!there) {
      const light = pen.createRadialGradient(x - 0.35 * round, y - 0.4 * round, 0.1 * round, x, y, round);
      light.addColorStop(0, body);
      light.addColorStop(1, core);
      dot(round);
      pen.fillStyle = light;
      pen.fill();
    }
    pen.globalAlpha = fade;
    pen.setLineDash(behind ? [3, 6] : []);
    for (const [wide, colour] of [[2.6 + 2 * RIM, edge], [2.6, core]]) {
      dot(Math.max(7, round + 4));
      pen.lineWidth = wide;
      pen.strokeStyle = colour;
      pen.stroke();
    }
    if (!(at[2] > 0)) return;
    if (there && Math.hypot(at[0] - x, at[1] - y) < round + 2) return; // it is still upon its own beginning
    pen.globalAlpha = fade * (hidden[0] ? 0.6 : 1);
    pen.setLineDash([]);
    pen.beginPath();
    pen.arc(at[0], at[1], 2.8, 0, 7);
    pen.fillStyle = edge;
    pen.fill();
    pen.lineWidth = 1.4;
    pen.strokeStyle = core;
    pen.stroke();
  }
}
const SPOT_ = [0, 0, 0], HSL = {}, TONE = new THREE.Color();

// ------------------------------------------------------------ the living cell

export class Living {
  constructor(lens, { slower, shutter = null }) {
    Object.assign(this, { lens, slower, opens: shutter });
    this.wanted = true; // the switch on the page (the Scale card)
    this.roaming = null; // what is loose and has left the places it has in a still picture, or null
    this.sets = new WeakMap(); // for a size of the cell drawn, what is loose in it (`making`)
    this.says = null; // the words beside the look's switch, whose time changes on the way in
    this.knob = null; // where one stands on the road, in the Scale card
    this.laid = null; // the road as it was laid last, and for what window
    this.field = new Field(lens); // the cells between the sheet and an organ
    this.nearest = null; // what is drawn near the eye now, to scale
    this.marked = null; // one that was pressed, and is followed (`Marked`)
    this.drawing = () => this.follow();
  }

  /** Whether the picture is one that stands: a still one, or this device asks for no motion. */
  get still() {
    const { stage } = this.lens;
    return Boolean(stage.reducedMotion || stage.rig?.instant);
  }

  /** Whether what is loose walks in the species shown: its file says how warm its cell is kept, from which the paces follow. One that says nothing has the road, and its cell is drawn as in any other view. */
  get may() {
    return Boolean(this.kept);
  }

  /** Whether the look is on and nothing stands against it: no colour by status, no flux, no saved run. At Standard the cell has no dress, and lives as well, but on a device that had to give its crowd's drift up. */
  get dressed() {
    const { finery, stage } = this.lens;
    return this.may && Boolean(finery?.row || (finery && stage.level === "standard" && stage.look?.on("drift"))) && quiet(this.lens);
  }

  /** Whether what is loose may be anywhere but at its first place now. */
  get free() {
    return !this.still && this.dressed;
  }

  /** Whether nothing moves by itself, the look's own slow shimmer and jostling with it: the switch is off, a still picture was asked for, or the picture says a status, a flux or a saved run. */
  get stands() {
    const { lens } = this;
    return this.may && (!this.wanted || this.still || lens.colourBy !== "biology" || lens.flux.flowing || Boolean(lens.stagePlayer?.playing));
  }

  /** Whether it moves now, or is about to. */
  get on() {
    return this.wanted && this.free;
  }

  get speeds() {
    return SPEEDS;
  }

  /** What moves in the picture as it stands, for one that is drawn only there (core/partly.js); null where something else does too. `alone`: the view's own step changed nothing but this (cell.js, `update`). */
  get movers() {
    const { roaming, lens } = this;
    if (!this.alone || !this.on || !roaming || roaming !== this.sets.get(lens.cells[lens.sizeMode]) || lens.finery?.shade?.due || this.nearest?.changed) return null;
    if (lens.stage.numbers.shimmer.value > 0 && !this.shimmerStands) return null; // every picture is whole there, so nothing is asked of any
    const crowds = roaming.crowds.filter((crowd) => isSeen(crowd) || crowd === this.marked?.crowd);
    return crowds.every(({ things }) => things) ? [...new Set(crowds.flatMap(({ things }) => things))] : null;
  }

  /** For how many milliseconds the membranes' shimmer may stand here (SHIMMER). */
  get shimmerStands() {
    const { sizeMode, stage: { level, rig } } = this.lens, near = sizeMode === "real" && rig.distance < 1.6 * this.road().marks.find(({ id }) => id === "molecule").distance;
    return SHIMMER[near ? "molecules" : "elsewhere"][level];
  }

  /** What the page's switch says and does (the Scale card); null where there is nothing to switch. */
  get motion() {
    return this.may && !this.lens.stage.reducedMotion ? { on: this.wanted, set: (on) => this.set(on) } : null;
  }

  /** The switch on the page. Off, all that the picture moves by itself stands where it is, and the page comes to rest. */
  set(wanted) {
    this.wanted = wanted;
    this.enter();
    this.lens.onChrome?.();
    this.tell();
    this.lens.stage.invalidate();
  }

  /** What the page says of the motion and its speed, wherever it stands: in the Scale card, and in the card of one that was pressed. */
  tell() {
    this.knob?.pace.tell();
    this.marked?.pace?.tell();
    this.marked?.tell();
  }

  /** Another speed, chosen on the page: what walks goes on from where it is. The address says it from then on, in the same entry of the browser's history. */
  hasten(slower) {
    this.slower = slower;
    this.tell();
    this.lens.stage.invalidate();
    try {
      const url = new URL(location.href);
      url.searchParams.set("living", slower === SLOWER ? 1 : slower);
      history.replaceState(history.state, "", url);
    } catch {
      // A page in a frame that keeps its address.
    }
  }

  /** The address is another entry's, after the browser's back or forward: its speed. */
  heed() {
    this.slower = livingAsked()?.slower ?? this.slower;
    this.tell();
  }

  /** The view is come to, or left: the look's own shimmer stands with the rest, and no other view is held by it. */
  enter() {
    const { decoration, beforeDraw } = this.lens.stage;
    beforeDraw?.add(this.drawing);
    if ((this.stood = this.stands)) decoration.pause("motion");
    else decoration.resume("motion");
  }
  leave() {
    const { decoration, beforeDraw } = this.lens.stage;
    beforeDraw?.delete(this.drawing);
    decoration.resume("motion");
    this.go(null);
    this.drifts();
  }

  /** A step of `real` milliseconds. Returns whether the picture may stand still from here on. */
  step(real) {
    const { lens } = this, cell = lens.cells[lens.sizeMode], set = this.loose();
    this.go(this.free && set.ready ? set : null);
    if (this.roaming && this.wanted) {
      const page = Math.min(real, MOST) / 1000, dt = page * this.clock, least = (0.25 * this.near) / STOP / cell.frame.u, { level, rig: { distance } } = lens.stage, hurried = distance !== this.from, few = level === "standard" ? 1 : 2;
      this.from = distance;
      if (page > 0 && this.wanted) this.sight(set, cell.frame.u);
      for (const crowd of set.crowds) if (isSeen(crowd)) crowd.step(dt, page, this.shutter, least, hurried, few); // what is not drawn stands meanwhile
      this.marked?.step(dt, page, least);
    }
    const led = this.marked?.follow(Math.min(real, MOST) / 1000) ?? false;
    return this.stands && !led;
  }

  /** What is loose in the size shown: made while nobody waits, and until then all of it stands. A picture that stands has it too, for what is seen near the eye. */
  loose() {
    const { lens } = this, cell = lens.cells[lens.sizeMode];
    let set = this.sets.get(cell);
    if (!set) this.sets.set(cell, (set = { crowds: [], ready: false }));
    if (this.dressed && !set.ready && !set.off) (set.off = lens.stage.meanwhile(this.making(cell, set))).first?.();
    else if (set.off?.gone && !set.ready) set.off = null; // the card was lost under it: begun anew
    return set;
  }

  /**
   * Seen from near, only what is in the window or not far out of it goes on picture by picture; what is out of sight goes seldom and far (`Crowd.away`), so that as many come into the window as leave it. Looked at anew as
   * the eye moves, and while it rests one crowd after another.
   */
  sight(set, u) {
    const { camera, rig } = this.lens.stage, { near } = this, eye = camera.position, all = near > 0.5, turned = this.eyed ? Math.max(eye.distanceTo(this.eyed.eye), rig.target.distanceTo(this.eyed.target)) : Infinity;
    if (this.eyed?.set === set && this.eyed.all === all && (all || turned < 0.1 * rig.distance)) {
      if (all || ++this.eyed.pictures % AGAIN) return;
      const large = set.crowds.filter(isLarge), crowd = large[(this.eyed.pictures / AGAIN) % (large.length || 1)];
      if (crowd) crowd.walkers.only = inWindow(crowd, this.window(u));
      return;
    }
    this.eyed = { set, all, eye: eye.clone(), target: rig.target.clone(), pictures: 0 };
    const large = set.crowds.filter(isLarge), window = this.window(u);
    for (const crowd of large) crowd.walkers.only = all ? null : inWindow(crowd, window);
  }

  /** What the window holds now, for `inWindow`. */
  window(u) {
    const { camera, rig } = this.lens.stage;
    return { u, eye: camera.position, way: rig.target.clone().sub(camera.position).normalize(), wide: 1.35 * Math.tan((camera.fov * Math.PI) / 360) * Math.hypot(1, camera.aspect), more: 0.1 * rig.distance };
  }

  /** What is loose leaves its first place, or is back there at once, before a colour, a flux or a still picture goes by it. */
  go(set) {
    if (set === this.roaming) return;
    const { lens, marked } = this;
    this.unmark();
    this.roaming?.crowds.forEach((crowd) => crowd.home());
    this.roaming = set;
    if (marked && lens.active) lens.refresh(); // its part is chosen as any other again
  }

  /**
   * The look's own drift of the crowd (core/materials.js) gives way to the walk, and already while that is being made: all would else leap to its place as it begins. Set before each picture,
   * for each time the look is put on (a level taken) it sets the drift going again.
   */
  drifts() {
    const { active, stage: { numbers, look } } = this.lens;
    if (numbers) numbers.drift.value = look?.on("drift") && !(active && (this.free || this.roaming)) ? 1 : 0;
  }

  /** How much nearer than at the cell's own stop, in a window as high as that, the eye is: 1 there, and less the nearer it is; farther off no more than a little. */
  get near() {
    const { stage } = this.lens;
    return Math.min(1.25, ((2 * stage.rig.distance * Math.tan((stage.camera.fov * Math.PI) / 360)) / Math.max(1, stage.height)) * STOP);
  }

  /** For how long what is shown is smoothed: by the speed, but where the address says it. */
  get shutter() {
    return this.opens ?? shutterOf(this.slower);
  }

  /** How many seconds go by in the cell in one of the page's. */
  get clock() {
    return this.near ** 2 / this.slower;
  }

  /** Before each picture. */
  follow() {
    const { lens } = this, own = lens.active && lens.living === this, set = own && lens.cells[lens.sizeMode] ? this.loose() : null, near = set?.ready ? set.near : null;
    this.field.follow(own);
    if (own) this.drifts();
    if (own && this.stood !== this.stands) this.enter();
    if (this.nearest !== near) this.nearest?.follow(false);
    if (near) near.follow(this.dressed, smooth(0.9, 0.5, lens.stage.rig.distance / this.road().marks.find(({ id }) => id === "cell").distance));
    this.nearest = near;
    if (this.says && this.on && this.told !== (this.told = this.words())) (this.says.textContent = this.told), this.tell();
  }

  /** How the cell shown is kept, by its species' file. */
  get kept() {
    return this.lens.species?.levels?.find(({ id }) => id === "cell")?.kept;
  }

  /** Where the paces are from. */
  get sources() {
    const { celsius } = this.kept ?? {}, slower = PACES.atp / pacesOf(this.kept).atp;
    return `${SOURCES}${this.nearest ? DENSE : ""}${slower < 1.05 ? "" : ` Those are of warm cells; this one is taken to be at ${celsius} °C, the picture's choice, where all goes ${slower.toFixed(1)} times slower, worked out from how thick water is.`}`;
  }

  /** Whether the schematic close-up shows, whose channel, with what goes through it, is drawn too large. */
  get close() {
    return this.lens.sizeMode === "schematic" && this.lens.zones?.find(({ name, mode }) => name === "molecules" && mode === "schematic")?.fade > 0.5;
  }

  /** The sentences on the page. */
  words() {
    const { lens, close } = this, larger = close ? enlargementOf("schematic", lens.u) : 1;
    // A thing drawn larger than it is goes as much farther on the page, so in the same picture its time is slower by the square of that.
    return `1 second here is ${timeWords(this.clock / larger ** 2)} ${close ? `at the membrane, drawn some ${Number(larger.toPrecision(1))} times too large` : "in the cell"}. An illustration, not a run: chance moves what is loose, at measured paces.${this.nearest?.much > 0.5 ? NEARBY : ""}`;
  }

  /** The same as a piece of the page that keeps up with the zoom; null while nothing moves. */
  note() {
    if (!this.on) return null;
    this.says ??= document.createElement("span");
    this.says.title = this.sources;
    this.says.textContent = this.told = this.words();
    return this.says;
  }

  // ------------------------------------------------------------ one of them, followed

  /** Whose card opens for a thing in the picture: null where it has none. */
  cardOf(object) {
    let id = null;
    for (let node = object; node && id === null; node = node.parent) id = node.userData.pick ?? null;
    return typeof id === "string" && this.lens.has(id) ? id : null;
  }

  /**
   * What a press or the hand's pointer at `x`, `y` meets: `hit`, which the picture itself gives there, or one of the loose things (`one`), which are small. One that is drawn some size is met where it is
   * seen, before what lies behind it. A finger meets it a little way beside it too, where else it would open the cytoplasm or nothing; beside the cell, with a card open, only just, for there a press closes the card. And in
   * the open cytoplasm, and on a part that is itself of loose things, the nearest that has that very card, however deep in the gel: there the card that opens is today's. What is clear, or but a line (which a
   * press meets from far off, and so gives way only to what is right there), stands before nothing: there it is asked of the cell itself what it hides (cell_rooms.js).
   */
  meets(hit, { x, y }, touch = false) {
    const { lens, roaming } = this, id = hit?.id ?? null, { isLine: line, material } = hit?.object ?? {}, clear = line || (material?.transparent && material.opacity < CLEAR), plain = id === null || id === lens.capabilityByPart.get("cytoplasm")?.id;
    if (!roaming) return hit;
    const spot = [0, 0, 0], { u } = lens, eye = eyeOf(lens.stage, u), from = lens.stage.camera.position.toArray().map((x) => x / u), hides = (at, gel) => clear && roaming.rooms?.hides(at, from, gel), behind = hit && !clear ? eye(hit.point.x / u, hit.point.y / u, hit.point.z / u, spot)[2] : Infinity;
    const nearest = (slack, may, gel) => {
      let best = null;
      for (const crowd of roaming.crowds) {
        if (!crowd.part || crowd.zone.fade < 0.05) continue;
        const { count } = crowd.walkers, some = crowd instanceof Dots ? DOT : 0;
        if (!may(crowd, some)) continue;
        for (let k = 0; k < count; k++) {
          eye(...crowd.spot(k, spot), spot);
          if (!(spot[2] > 0) || Math.abs(spot[0] - x) > slack + 200 || Math.abs(spot[1] - y) > slack + 200) continue;
          const wide = some || crowd.half(k, u) * eye.scale / spot[2], off = Math.hypot(spot[0] - x, spot[1] - y) - wide;
          if (off < Math.min(slack, best?.off ?? Infinity) && may(crowd, wide) && crowd.drawn(k) && !hides(crowd.spot(k), gel)) best = { crowd, k, off, before: spot[2] - (wide * spot[2]) / eye.scale };
        }
      }
      return best;
    };
    // In a narrow window the cell is drawn smaller, and all in it.
    const small = Math.min(1, lens.stage.width / 900), large = (least) => (_, wide) => !wide || wide >= least * small, on = nearest(touch ? 0 : 1, large(SEEN));
    const one = (on && on.before < behind ? on : null) ?? (touch && (plain || line) ? nearest(line || (id === null && lens.selected) ? 5 : 10, large(LARGER)) : null) ?? (id ? nearest(!plain ? 3 : touch ? 22 : 7, (crowd) => crowd.part === id, Infinity) : null);
    return one ? { id: one.crowd.part, point: hit?.point ?? null, one } : hit;
  }

  /** The visitor pressed: one of them, which is followed from here on, or something else. Returns whether it was one. */
  mark(hit) {
    if (!hit?.one || !this.roaming) return false;
    this.unmark();
    this.marked = new Marked(this, hit.one, this.roaming.zone);
    return true;
  }

  /** The part whose card is open now: that of the one just pressed, whose flux waits until it is asked for, for a flux would send it home; or another, or none, and its way is at an end. */
  choose(id) {
    const { marked } = this;
    if (!marked) return;
    if (marked.id !== id) this.unmark();
    else if (marked.fresh) this.lens.flux.hold(id);
    else marked.stay();
    marked.fresh = false;
  }

  unmark() {
    this.marked?.end();
    this.marked = null;
  }

  /** Escape: the eye goes with it no longer. Returns whether it did. */
  escape() {
    return this.marked?.stay() ?? false;
  }

  /** Whether the eye may stay as near as it is, though it looks at the cell's middle, where it is else kept `least` away: it was led there. So it is until it has gone as far off as that. */
  led(least, distance) {
    return (this.eased = Boolean(this.marked?.led) || (Boolean(this.eased) && distance < least));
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
        else if (object.isInstancedMesh && !object.material.userData.look) for (let k = 0; k < object.count; k++) places.push({ at: new THREE.Vector3().setFromMatrixPosition((object.getMatrixAt(k, M), M)), size: 0.9 }); // to scale: so near that a ribosome beside it is seen to have two parts, and to go about
      }
      // The nearest, and of those the higher, for the cut opens it; one that runs into a larger body (a leaf's green ones, which wear their colour in life) only where there is no other.
      const bodies = [];
      lens.zones.find(({ name, mode }) => name === "cell" && mode === lens.sizeMode).root.traverse((object) => {
        if (!object.isInstancedMesh || !(lens.finery?.plainOf(object) ?? object.material)?.userData?.natural) return;
        if (!object.geometry.boundingBox) object.geometry.computeBoundingBox();
        for (let k = 0; k < object.count; k++) bodies.push({ half: object.geometry.boundingBox.max, to: (object.getMatrixAt(k, M), M.clone().invert()) });
      });
      const crossed = ({ at, size }) => bodies.some(({ half, to }) => (P.copy(at).applyMatrix4(to), (P.x / (half.x + size)) ** 2 + (P.y / (half.y + size)) ** 2 + (P.z / (half.z + size)) ** 2 < 1));
      const far = (one) => (one.far ??= one.at.distanceTo(close) + 2 * Math.abs(one.at.y * u - close.y) + (crossed(one) ? 1e6 : 0)), best = places.length ? places.reduce((one, other) => (far(other) < far(one) ? other : one)) : null;
      const stop = best && { id: ORGANELLE, zone: "cell", label: entity.label, entity, size: [5.5 * best.size * u, 3.7 * best.size * u], target: best.at.multiplyScalar(u), azimuth: 0.52, polar: 0.74 };
      this.found = { stops, stop };
    }
    return this.found.stop;
  }

  // ------------------------------------------------------------ what moves

  /** Which loose kind a surface is of: what its builder says, else the crowd that drifts by its hue; null for what stands. */
  kindOf(plain) {
    const { moves, jostle, hue } = plain?.userData ?? {};
    return moves ?? (jostle ? (hue === "bioRibosome" ? "ribosome" : "protein") : null);
  }

  /** Whether a surface's things leave their places, so that the light's shadows are drawn without them. */
  walks(plain) {
    return this.may && !this.still && Boolean(this.kindOf(plain));
  }

  /** What is loose in one size of the cell: its rooms and its walkers, in pieces (core/making.js). */
  *making(cell, set) {
    const { lens } = this, { walls, frame } = cell, { layout } = walls, { u } = frame, reach = 1.6 * frame.equator.widest + 4, crowds = [], paces = Object.fromEntries(Object.entries(pacesOf(this.kept)).map(([kind, pace]) => [kind, pace / u ** 2]));
    const rooms = new Cytoplasm(walls);
    yield* rooms.making();
    const zone = lens.zones.find(({ name, mode }) => name === "cell" && mode === layout.mode), close = lens.zones.find(({ name, mode }) => name === "molecules" && mode === layout.mode);
    const placesOf = (object, from = 0, to = Infinity) => {
      if (object.isPoints) return object.geometry.attributes.position.array.slice(3 * from, 3 * Math.min(to, object.geometry.attributes.position.count));
      return Array.from({ length: Math.min(to, object.count) - from }, (_, k) => (object.getMatrixAt(from + k, M), [M.elements[12], M.elements[13], M.elements[14]])).flat();
    };
    const add = function* (walkers, crowd, of = zone) {
      yield* walkers.settle?.() ?? [];
      yield* walkers.tried?.() ?? [];
      crowds.push(Object.assign(crowd, { zone: of }));
      yield;
    };
    const found = [];
    zone.root.traverse((object) => {
      const plain = lens.finery?.plainOf(object) ?? object.material, kind = (object.isPoints || object.isInstancedMesh) && !Array.isArray(plain) ? this.kindOf(plain) : null;
      if (kind) found.push({ object, kind });
    });
    /** A crowd as somebody finds it who presses one of it (`meets`): its kind, whose card opens, and what one alone walks in (cell_walk.js, `Alone`): its room without the edges that are the picture's choice. */
    const known = (crowd, kind, room = crowd.walkers.room, reach = crowd.walkers.reach) => Object.assign(crowd, { kind, part: this.cardOf(crowd.object ?? crowd.objects[0]), alone: () => ({ room, reach }) });
    let seed = 1;
    const { real } = layout, ribosomes = found.filter(({ object, kind }) => kind === "ribosome" && object.isInstancedMesh).map(({ object }) => object);
    for (const { object, kind } of found) {
      seed += 1;
      if (kind === "protein") {
        const walkers = new Walkers(placesOf(object), { pace: paces.protein, reach: real ? 0.3 : 0.12, tight: 0.1, seed, room: rooms.room({ clear: real ? 0.02 : 0.1 }) });
        yield* add(walkers, known(object.isPoints ? new Dots(walkers, object, reach) : new Copies(walkers, [object], reach), kind));
      } else if (kind === "atp") {
        // It goes all through the cytoplasm. In the schematic picture, where it is a few large grains, two edges are the picture's choice: how deep under the cut it is drawn, for deeper it is not seen
        // (without that, 5 of 15 were left there after a minute or three), and that one of them stays near their name.
        const places = placesOf(object), name = new THREE.Vector3(-0.9, CUT + 0.2, 7.3), named = real ? -1 : Array.from({ length: places.length / 3 }, (_, k) => k).find((k) => P.fromArray(places, 3 * k).distanceTo(name) < 2.6);
        const room = rooms.room(real ? { clear: 0.01, high: CUT + 0.2 } : { clear: 0.15, low: CUT - 1.6, high: CUT + 0.45, stay: { at: name, within: (k) => (k === named ? 2.6 : Infinity) } });
        const walkers = new Walkers(places, { pace: paces.atp, reach: FUEL_STEP[layout.mode], tight: 0.15, most: real ? 6 : 100, seed, room });
        yield* add(walkers, known(object.isPoints ? new Dots(walkers, object, reach) : new Copies(walkers, [object], reach), kind, real ? room : rooms.room({ clear: 0.15, high: CUT + 0.45 })));
      } else if (kind === "ribosome" && object.isPoints) {
        const walkers = new Walkers(placesOf(object), { pace: paces.ribosome, reach: 0.12, seed, room: rooms.room({ clear: 0.012 }) });
        yield* add(walkers, known(new Dots(walkers, object, reach), kind));
      } else if (kind === "ribosome" && object === ribosomes[0]) {
        // Its two subunits go together. Of a crowd with threads in it only those that stand alone are loose.
        const walkers = new Walkers(placesOf(object, 0, standAlone(object)), { pace: paces.ribosome, turns: turnsOf(PACES.ribosome, RIBOSOME), reach: 0.12, seed, room: rooms.room({ clear: 0.1, low: CUT - 2.5, high: CUT }) });
        yield* add(walkers, known(new Copies(walkers, ribosomes, reach), kind, rooms.room({ clear: 0.1, high: CUT })));
      } else if (kind === "vesicle") {
        const walkers = new Walkers(placesOf(object), { pace: paces.vesicle, reach: 0.12, seed, room: rooms.room({ clear: 0, high: CUT + 1.4 }) });
        yield* add(walkers, known(new Copies(walkers, [object], reach), kind));
      } else if (kind === "ion") yield* this.ions({ object, layout, pace: paces.ion, seed, reach, add, placesOf, known });
    }
    yield* this.tokens({ cell, layout, paces, add, zone, close, known, seed: seed + 1 });
    if (real && cell.molecule.lipids) yield* this.nearby({ cell, set, found, rooms, paces, add, zone, close, reach, seed: seed + 20 });
    if (set.near && lens.stage.renderer) yield* shadersOf(lens.stage.renderer, [...set.near.dots, ...set.near.group.children], lens.drawnHow);
    for (const crowd of crowds.filter(isLarge)) yield void inWindow(crowd, this.window(u)); // as `Walkers.tried`: gone through once before somebody waits for it
    Object.assign(set, { crowds, rooms, zone, ready: true });
    lens.stage.invalidate?.();
  }

  /** To scale, what is seen near the eye (cell_near.js), and for the way there some more of the picture's dots, just above the cut face. */
  *nearby({ cell, set, found, rooms, paces, add, zone, close, reach, seed }) {
    const { lens } = this, { u } = cell.frame, partOf = (material) => zone.parts.concat(close.parts).find((part) => part.materials.includes(material)), plain = (object) => lens.finery?.plainOf(object) ?? object.material;
    const of = (kind) => { const material = plain(found.find((one) => one.kind === kind && (one.object.isPoints || kind === "ion")).object); return { material, part: partOf(material) }; };
    const [ion] = cell.molecule.ions, heads = cell.molecule.lipids.heads, sources = { protein: of("protein"), ribosome: of("ribosome"), atp: of("atp"), ...Object.fromEntries([["ion", ion], ["lipid", heads]].map(([name, object]) => [name, { material: plain(object), part: partOf(plain(object)) }])) };
    const toward = (this.organelle()?.target ?? cell.molecule.centre.clone().multiplyScalar(u)).clone().multiplyScalar(1 / u), near = new Near(lens, cell, zone), random = seeded(seed), thick = 0.25 / u, wide = 4.6 / u, middle = cell.molecule.centre.clone().lerp(toward, 0.55);
    for (const [kind, count] of [["protein", 3600], ["atp", 1400]]) {
      const room = rooms.room({ clear: 0.01 / u, low: CUT, high: CUT + thick }), places = [], rims = [], chance = seeded(seed + 1000);
      for (let k = 0; k < 40 * count && places.length < 3 * count; k++) {
        const far = wide * Math.sqrt(random()), turn = 2 * Math.PI * random(), x = middle.x + far * Math.cos(turn), y = CUT + random() * thick, z = middle.z + far * Math.sin(turn);
        if (random() < smooth(wide, 0.6 * wide, far) && room.at(x, y, z) === 1) {
          places.push(x, y, z);
          // They are fewer toward the edge of the stretch they are drawn in, and stay so: each has a round of its own that it keeps to, as wide as makes their share at every place what it is at first.
          rims.push(wide * (1 - 0.4 * (0.5 - Math.sin(Math.asin(1 - 2 * chance() * smooth(wide, 0.6 * wide, far)) / 3))));
        }
        if (k % 1500 === 1499) yield;
      }
      const dots = new THREE.Points(new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(places, 3)), sources[kind].material);
      Object.assign(dots.userData, { unpickable: true });
      near.dots.push(dots);
      zone.root.add(dots);
      const walkers = new Walkers(places, { pace: paces[kind], reach: 0.1, seed: (seed += 1), room: rooms.room({ clear: 0.01 / u, low: CUT, high: CUT + thick, stay: { at: middle.clone().setY(CUT), within: (k) => rims[k] } }) });
      yield* add(walkers, Object.assign(new Dots(walkers, dots, reach), { kind, part: sources[kind].part.entity.id, alone: () => ({ room: rooms.room({ clear: 0.01 / u, high: CUT + 0.2 }), reach: walkers.reach }) }));
    }
    Object.assign(near.crowds, Object.fromEntries(["protein", "ribosome", "atp"].map((kind) => [kind, found.filter((one) => one.kind === kind && one.object.isPoints).map(({ object }) => object)])));
    near.crowds.protein.push(near.dots[0]);
    near.crowds.atp.push(near.dots[1]);
    set.near = near;
    yield* near.making({ rooms, paces, turnsOf, sources, toward, seed, add: (crowd) => add(crowd.walkers, crowd, crowd.zone) });
  }

  /** The ions between the cells: in the gaps where three cells meet, and to scale, in clefts too narrow for a step, along those. */
  *ions({ object, layout, pace, seed, reach, add, placesOf, known }) {
    const { real } = layout, corners = object.geometry.userData.corners ?? 0, clear = real ? 0.0035 : 0.175, gaps = gapsRoom({ layout, clear }), all = [betweenCells({ layout, clear }), real ? BETWEEN : 0.07];
    if (!real) {
      const walkers = new UprightWalkers(placesOf(object), { pace, reach: 0.2, most: 200, seed, room: gaps }); // the cells' sides turn them back as mirrors do, and cost them nothing of their way. They are few, and may take more steps than a crowd
      return yield* add(walkers, known(new Copies(walkers, [object], reach), "ion", ...all));
    }
    const wide = new UprightWalkers(placesOf(object, 0, corners), { pace, reach: 0.25, most: 4, seed, room: gaps }), lane = cleft({ layout, clear });
    yield* add(wide, known(new Dots(wide, object, reach), "ion", ...all));
    const flat = placesOf(object, corners), narrow = new LaneWalkers(Array.from({ length: flat.length / 3 }, (_, k) => lane.of(P.fromArray(flat, 3 * k))).flat(), { pace, seed: seed + 100, spans: lane.spans, stretch: () => 1 });
    yield* add(narrow, Object.assign(known(new Dots(narrow, object, reach, lane.place).starting(corners), "ion", ...all), { own: ([x, y, z]) => { const own = lane.of({ x, y, z }); return lane.holds(own) ? own : null; } }));
  }

  /** What the picture moves by a script of its own while nothing here does (cell.js, `animate`): the water at its corners, the signals, and the ions at the close-up's channel. */
  *tokens({ cell, layout, paces, add, zone, close, known, seed }) {
    const { outline, cells } = layout, rest = this.lens.resting ?? 0.35;
    for (const [n, stream] of cell.streams.entries()) {
      const { reach, drops, side, inward } = stream, from = -0.9 * reach, wide = 0.28 * reach, width = (way) => 0.05 * reach + (wide - 0.05 * reach) * smooth(0.18 * reach, 0.5 * reach, Math.abs(way));
      const places = drops.flatMap((_, k) => { const t = (rest * 0.2 + k / drops.length) % 1; return [inward ? reach - t * reach * 1.9 : from + t * reach * 1.9, 0, 0]; });
      const walkers = new GateWalkers(places, { pace: paces.water, reach: 0.1 * reach, seed: seed + n, ends: [from, reach], width });
      yield* add(walkers, new Passing(walkers, { objects: drops, at: stream.at, side, rise: 0.4, size: (way) => 0.55 + 0.45 * Math.sin(Math.PI * clamp((way - from) / (reach - from), 0, 1)) }), zone);
    }
    if (cell.signals.length) {
      const source = cell.signalPath(0.03), end = cell.signalPath(1).distanceTo(source), places = cell.signals.flatMap((_, k) => cell.signalPath((rest * 0.08 + k / cell.signals.length) % 1).toArray());
      // Outside the cells, and above the cut where the picture has taken their tops away.
      const outside = (x, y, z) => outline.depth(x, z) < -0.05 && (y >= CUT || (y > layout.BASE + 0.4 && !cells.some((one) => outline.depth(x - one.x, z - one.z) > -0.02))), at = (x, y, z) => (y > CUT + 3.4 || y < CUT - 1.2 || !outside(x, y, z) ? 0 : 1);
      const walkers = new Walkers(places, { pace: paces.signal, reach: 0.15, seed: seed + 7, room: { at } });
      yield* add(walkers, known(new Signals(walkers, cell.signals, source, end), "signal", { at: (x, y, z) => (outside(x, y, z) ? 1 : 0) }), zone);
    }
    const { ions, pore, ionPath } = cell.molecule;
    if (!pore || !ions.length) return;
    const { side, from, to, unit, half, wide, band } = pore, width = (way) => half + (wide - half) * Math.max(smooth(band[1], band[1] + 0.35 * (to - band[1]), way), smooth(-band[0], -band[0] + 0.35 * (band[0] - from), -way));
    const places = ions.flatMap((_, k) => [to - ((rest * 0.3 + k / ions.length) % 1) * (to - from), 0, 0]), walkers = new GateWalkers(places, { pace: paces.inside / unit ** 2, reach: 0.02 * (to - from), seed: seed + 9, ends: [from, to], width });
    yield* add(walkers, known(new Passing(walkers, { objects: ions, at: (way) => ionPath((to - way) / (to - from)), side: side.clone().multiplyScalar(unit), rise: 0.6 * unit }), "ion"), close);
  }
}

// What a visitor reads who points at the sentence: a value only where its paper is openly licensed.
const SOURCES = "Brownian motion: each loose thing takes steps by chance alone, at the pace measured for its kind, and walls turn it back. Ribosomes: 0.1 to 0.4 µm²/s (doi 10.7554/eLife.10415). Vesicles: 0.06, in a nerve's ending (10.7554/eLife.15133). How fast the others go is set from 10.1016/S0006-3495(97)78835-0 (proteins), 10.1016/0304-4165(96)00053-0 and 10.1126/science.166.3910.1297 (ATP), 10.1002/mrm.20444 (ions, water) and 10.1083/jcb.200202050 (lipids). Each is one study: an indication. Organelles, at 0.03 to 0.07 (10.1371/journal.pone.0086847), would go less than a pixel in a second, and stand; so do chromatin, channels and pumps.";
const NEARBY = " Sizes and numbers as in a cell, but 1 ion in 20; shapes, and how a lipid trembles, are the picture's choice.", DENSE = " No ribosome is drawn between the eye and the channel or the pump. How dense: set from 10.1016/j.cell.2018.05.042 (ribosomes), 10.1002/bies.201300066 (proteins) and 10.1007/BF00928361 (ATP).";
