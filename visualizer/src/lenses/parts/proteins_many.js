// A cell's own proteins where the slab under its cut holds tens of thousands (parts/proteins.js says what the slab is; schema/
// SPECIES_SHAPES.md, "The cell's proteins by kind"): the same sample by the same rule, placed in arrays and drawn as one thing, so that every
// protein that was counted there stands there, at every graphics level. Nothing here names a species.
//
//   MANY             from how many the slab's proteins are drawn this way
//   wantedIn         how many the slab holds
//   slabOf           what part of the cell the slab holds, of each place a protein may stand in
//   proteinsInMany   which proteins stand in the slab, and where
//
// A cell of two membranes has three more places than one of one: between them, on the outer one's inner face, and in the outer one. And the
// copies may stand for another cell than the one drawn, a longer or a wider one of the same kind (`counted_in`): the slab then holds what a
// slab of that cell of the same size would, so that the crowd is as dense as it was counted, whatever size the picture's cell has.

import * as THREE from "../../three.js";
import { seeded } from "./geometry.js";
import { acrossOf } from "./proteins.js";

export const MANY = 6000;

/** The surface and the volume of a rod with round ends, `length` long and `across` wide, each less `by` at every side. */
function rod(length, across, by = 0) {
  const r = across / 2 - by, straight = length - across;
  return { area: 2 * Math.PI * r * straight + 4 * Math.PI * r * r, volume: Math.PI * r * r * straight + (4 / 3) * Math.PI * r ** 3 };
}

/**
 * What the slab holds, as a share of all there is in the cell: of its inside, of its cell membrane, of the space beyond it and of its outer
 * membrane; and where each lies, in nanometres out from the cell membrane's middle. `volume`: the inside of the cell that was counted, in
 * cubic nanometres.
 */
export function slabOf({ nm, slab, body, outline, membraneNm, parts, frame }) {
  const grown = parts.proteins.counted_in, outer = frame.scale.envelope?.outer ?? null, half = membraneNm / 2;
  const deep = slab / nm, section = body.section / nm ** 2, round = (out) => outline.length / nm + 2 * Math.PI * out;
  if (!grown) {
    const volume = body.volume / nm ** 3, ring = (outline.length * slab) / body.area;
    return { inside: (section * deep) / volume, membrane: ring, between: ring, outer: ring, volume, half, outerAt: outer?.at ?? 0, outerHalf: (outer?.thick ?? 0) / 2 };
  }
  // The counted cell's surface is a rod's of its length and width; its volume is the one its paper gives, less the share that the envelope takes of such a rod.
  const reach = outer ? outer.at + outer.thick / 2 : half, length = grown.length_um * 1000, across = grown.across_um * 1000;
  const whole = rod(length, across), within = rod(length, across, reach + half), volume = grown.volume_um3 * 1e9 * (within.volume / whole.volume);
  const ringAt = (out) => (round(out) * deep) / rod(length, across, reach - out).area, middle = outer ? (half + outer.at - outer.thick / 2) / 2 : 0;
  return { inside: (section * deep) / volume, membrane: ringAt(0), between: ringAt(middle), outer: ringAt(outer?.at ?? 0), volume, half, outerAt: outer?.at ?? 0, outerHalf: (outer?.thick ?? 0) / 2 };
}

/** Which share of the slab a kind's copies are drawn from, by its side. */
const PLACE = { inside: "inside", "not known": "inside", in: "membrane", between: "between", "on outer": "between", outer: "outer", outside: "outer" };
/** How many proteins the slab holds. */
export function wantedIn(env, kinds) {
  const share = slabOf(env), copies = kinds.columns.indexOf("copies"), side = kinds.columns.indexOf("side");
  return kinds.rows.reduce((sum, row) => sum + row[copies] * share[PLACE[row[side]] ?? "inside"], 0);
}

/** The order they are placed in: what has the least room first. */
const ORDER = ["in", "outer", "on outer", "between", "outside", "inside", "not known"];
const TRIES = { in: 400, outer: 400 }, ELSE = 120; // a protein is given up after so many places were taken: said, not hidden
const PIECE = 2000; // places tried between two pieces of work (core/making.js): by what is tried, since a kind that finds no more room tries the longest

/** How far, about, a point is from an ellipsoid (0 or less within it), the point in its own axes: the first step of the way there, close enough for a neighbour's room. */
function off(x, y, z, a, b, c) {
  const k = Math.hypot(x / a, y / b, z / c);
  return k < 1e-6 ? -Math.min(a, b, c) : (k * (k - 1)) / Math.hypot(x / (a * a), y / (b * b), z / (c * c));
}

/** The ribosomes in the slab, as what is placed after them asks: whether a ball meets one. Each is its two ellipsoids, in a grid of squares as wide as one reaches. */
function among({ placed }, shape, nm, most, room) {
  const parts = ["large", "small"].map((name) => ({ half: shape[name].across_nm.map((across) => (across / 2) * nm), centre: new THREE.Vector3(...shape[name].centre_nm).multiplyScalar(nm), axes: shape[name].axes.map((axis) => new THREE.Vector3(...axis)) }));
  const far = Math.max(...parts.map(({ half, centre }) => centre.length() + Math.max(...half))) + most + room, side = far, grid = new Map(), key = (i, k) => i * 65536 + k;
  for (const { position, turn } of placed) {
    const own = parts.map(({ half, centre, axes }) => ({ half, at: centre.clone().applyQuaternion(turn).add(position), axes: axes.map((axis) => axis.clone().applyQuaternion(turn)) }));
    const i = Math.floor(position.x / side) + 32768, k = Math.floor(position.z / side) + 32768;
    for (let di = -1; di <= 1; di++) for (let dk = -1; dk <= 1; dk++) {
      const at = key(i + di, k + dk);
      if (!grid.has(at)) grid.set(at, []);
      grid.get(at).push({ position, own });
    }
  }
  return (point, radius) => {
    for (const { position, own } of grid.get(key(Math.floor(point.x / side) + 32768, Math.floor(point.z / side) + 32768)) ?? []) {
      if (position.distanceToSquared(point) > (far - most + radius) ** 2) continue;
      for (const { half, at, axes } of own) {
        const x = point.x - at.x, y = point.y - at.y, z = point.z - at.z, along = (axis) => x * axis.x + y * axis.y + z * axis.z;
        if (off(along(axes[0]), along(axes[1]), along(axes[2]), half[0], half[1], half[2]) < radius + room) return true;
      }
    }
    return false;
  };
}

/**
 * The proteins of the slab, as arrays: `at` (x, y, z and radius of each, in the cell's frame), `kind` (the row of `kinds.rows`), and of each side
 * how many the slab holds (`wanted`) and how many found room (`placed`). By lot within each place, in proportion to the copies, as
 * proteinsByKind draws them. None meets another or a ribosome.
 */
export function* proteinsInMany(env, kinds, ribosomes, taken = []) {
  const { nm, slab, outline, inside, cut } = env, random = seeded(5101), share = slabOf(env);
  const [copies, length, side] = ["copies", "length", "side"].map((name) => kinds.columns.indexOf(name)), { rows } = kinds;
  const radii = Float64Array.from(rows, (row) => (acrossOf(row[length]) / 2) * nm), most = Math.max(...radii, ...taken.map((ball) => ball.radius));
  // How many stand in each place, and which kinds: a lot for each, the kinds then the largest first.
  const wanted = {}, lots = [];
  let all = 0;
  for (const where of ORDER) {
    const own = rows.flatMap((row, index) => (row[side] === where ? [index] : [])), upTo = new Float64Array(own.length), drawn = new Uint32Array(own.length);
    let sum = 0;
    own.forEach((index, at) => (upTo[at] = sum += rows[index][copies]));
    wanted[where] = Math.round(sum * share[PLACE[where]]);
    for (let count = 0; count < wanted[where]; count++) {
      const ticket = random() * sum;
      let low = 0, high = own.length - 1;
      while (low < high) {
        const middle = (low + high) >> 1;
        if (upTo[middle] > ticket) high = middle;
        else low = middle + 1;
      }
      drawn[low] += 1;
    }
    all += wanted[where];
    lots.push({ where, list: own.map((index, at) => [index, drawn[at]]).filter(([, count]) => count).sort((a, b) => radii[b[0]] - radii[a[0]] || a[0] - b[0]) });
    yield;
  }
  // A flat grid of squares as wide as the largest is across: the slab is hardly deeper than that. Each square's first ball, and each ball's next.
  const room = all + taken.length, at = new Float32Array(4 * room), kind = new Uint16Array(all), next = new Int32Array(room).fill(-1);
  const reach = outline.widest + (share.outerAt + share.outerHalf) * nm + 3 * most, side_ = 2 * most * 1.0001, across = Math.ceil((2 * reach) / side_) + 1, first = new Int32Array(across * across).fill(-1);
  const square = (value) => Math.floor((value + reach) / side_);
  let count = 0;
  const put = (x, y, z, radius, index) => {
    at.set([x, y, z, radius], 4 * index);
    const own = square(x) * across + square(z);
    next[index] = first[own];
    first[own] = index;
  };
  taken.forEach((ball, index) => put(ball.position.x, ball.position.y, ball.position.z, ball.radius, all + index));
  const free = (x, y, z, radius) => {
    const i = square(x), k = square(z);
    for (let a = i - 1; a <= i + 1; a++) for (let b = k - 1; b <= k + 1; b++) {
      for (let other = first[a * across + b]; other >= 0; other = next[other]) {
        const o = 4 * other, dx = at[o] - x, dy = at[o + 1] - y, dz = at[o + 2] - z, apart = at[o + 3] + radius;
        if (dx * dx + dy * dy + dz * dz < apart * apart) return false;
      }
    }
    return true;
  };
  const meets = among(ribosomes, env.ribosome, nm, most, 0.8 * nm), point = new THREE.Vector3();
  const { half, outerAt, outerHalf } = share, far = outerAt - outerHalf;
  /** How far out from the cell membrane's middle one of this radius stands, for each place but the inside. */
  const out = {
    in: () => 0,
    between: (radius) => half * nm + radius + random() * Math.max(0, (far - half) * nm - 2 * radius),
    "on outer": (radius) => far * nm - radius * 0.8,
    outer: () => outerAt * nm,
    outside: (radius) => (outerAt + outerHalf) * nm + radius * 0.6,
  };
  const placed = {};
  let steps = 0; // how many places were tried
  for (const { where, list } of lots) {
    const before = count, tries = TRIES[where] ?? ELSE, away = out[where];
    for (const [index, many] of list) {
      const radius = radii[index];
      for (let one = 0; one < many; one++) {
        for (let guard = 0; guard < tries; guard++) {
          if (++steps % PIECE === 0) yield;
          const y = cut - radius - random() * Math.max(0, slab - 2 * radius);
          if (away) {
            // The outline is the cut's; the membrane runs a little outside it deeper in the slab, and leans: `inside` says how far off it a point is, and the second step meets it.
            const s = random() * outline.length, offset = away(radius);
            let shift = offset + inside(outline.spot(s, 0, y));
            shift += offset + inside(outline.spot(s, shift, y));
            point.copy(outline.spot(s, shift, y));
          } else {
            point.set((random() * 2 - 1) * outline.widest, y, (random() * 2 - 1) * outline.apothem);
            if (inside(point) < radius + half * nm) continue;
          }
          if (!free(point.x, point.y, point.z, radius) || (!away && meets(point, radius))) continue;
          put(point.x, point.y, point.z, radius, count);
          kind[count++] = index;
          break;
        }
      }
      yield;
    }
    placed[where] = count - before;
  }
  return { at: at.slice(0, 4 * count), kind: kind.slice(0, count), count, wanted, placed, share, steps };
}
