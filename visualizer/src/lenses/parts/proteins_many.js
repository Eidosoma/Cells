// A cell's own proteins where the slab under its cut holds tens of thousands (parts/proteins.js says what the slab is; schema/
// SPECIES_SHAPES.md, "The cell's proteins by kind"): the same sample by the same rule, placed in arrays and drawn as one thing, so that every
// protein that was counted there stands there, at every graphics level. Nothing here names a species.
//
//   MANY             from how many the slab's proteins are drawn this way
//   wantedIn         how many the slab holds
//   slabOf           what part of the cell the slab holds, of each place a protein may stand in
//   nucleoidOf       the region that a free chromosome fills, in the picture
//   proteinsInMany   which proteins stand in the slab, and where: first those whose chains a published structure holds together
//
// A cell of two membranes has three more places than one of one: between them, on the outer one's inner face, and in the outer one. And the
// copies may stand for another cell than the one drawn, a longer or a wider one of the same kind (`counted_in`): the slab then holds what a
// slab of that cell of the same size would, so that the crowd is as dense as it was counted, whatever size the picture's cell has.

import * as THREE from "../../three.js";
import { seeded } from "./geometry.js";
import { acrossOf, PROUD, turned } from "./proteins.js";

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

/**
 * The region that a free chromosome fills, about the cell's middle: as long as the schematic thread reaches and 0.7 of the cell's
 * half-width across, the picture's choice. `holds` a point; `section` at a height, and `volume`, in the cell's units.
 */
export function nucleoidOf({ core, frame }) {
  const across = frame.outline.apothem * 0.7, length = Math.max(core.reach, across), middle = core.at.x;
  return {
    across, length, middle,
    holds: (point) => ((point.x - middle) / length) ** 2 + (point.y / across) ** 2 + (point.z / across) ** 2 < 1,
    section: (y) => Math.PI * length * across * Math.max(0, 1 - (y / across) ** 2),
    volume: (4 / 3) * Math.PI * length * across ** 2,
  };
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
const FARTHER = 1.1; // two places in the outer membrane are taken to be at most so many times as far apart as their steps along the outline and in depth say: by trial, the least that moves no ball of E. coli's (1.08 moved some; held by tests/cell-build/numbers.json)
const PIECE = 2000; // places tried between two pieces of work (core/making.js): by what is tried, since a kind that finds no more room tries the longest

/** How far, about, a point is from an ellipsoid (0 or less within it), the point in its own axes: the first step of the way there, close enough for a neighbour's room. */
function off(x, y, z, a, b, c) {
  const k = Math.hypot(x / a, y / b, z / c);
  return k < 1e-6 ? -Math.min(a, b, c) : (k * (k - 1)) / Math.hypot(x / (a * a), y / (b * b), z / (c * c));
}

/** The ribosomes in the slab, as what is placed after them asks: whether a ball meets one. Each is its two ellipsoids, in a grid
 * of squares as wide as one reaches, as plain numbers, since it is asked a hundred thousand times: 16 for each ellipsoid (the ribosome's middle, its own, its three axes, which of the two it is). In pieces (core/making.js). */
function* among({ placed }, shape, nm, most, room) {
  const parts = ["large", "small"].map((name) => ({ half: shape[name].across_nm.map((across) => (across / 2) * nm), centre: new THREE.Vector3(...shape[name].centre_nm).multiplyScalar(nm), axes: shape[name].axes.map((axis) => new THREE.Vector3(...axis)) }));
  const far = Math.max(...parts.map(({ half, centre }) => centre.length() + Math.max(...half))) + most + room, side = far, grid = new Map(), key = (i, k) => i * 65536 + k;
  for (const [index, { position, turn }] of placed.entries()) {
    if (index % 100 === 0) yield;
    const own = parts.flatMap(({ half, centre, axes }, part) => [...position, ...centre.clone().applyQuaternion(turn).add(position), ...axes.flatMap((axis) => axis.clone().applyQuaternion(turn).toArray()), part]);
    const i = Math.floor(position.x / side) + 32768, k = Math.floor(position.z / side) + 32768;
    for (let di = -1; di <= 1; di++) for (let dk = -1; dk <= 1; dk++) {
      const at = key(i + di, k + dk);
      if (!grid.has(at)) grid.set(at, []);
      grid.get(at).push(...own);
    }
  }
  const halves = parts.map(({ half }) => half);
  return (point, radius) => {
    const near = grid.get(key(Math.floor(point.x / side) + 32768, Math.floor(point.z / side) + 32768));
    if (!near) return false;
    const reach = (far - most + radius) ** 2;
    for (let o = 0; o < near.length; o += 16) {
      if ((near[o] - point.x) ** 2 + (near[o + 1] - point.y) ** 2 + (near[o + 2] - point.z) ** 2 > reach) continue;
      const x = point.x - near[o + 3], y = point.y - near[o + 4], z = point.z - near[o + 5], half = halves[near[o + 15]];
      if (off(x * near[o + 6] + y * near[o + 7] + z * near[o + 8], x * near[o + 9] + y * near[o + 10] + z * near[o + 11], x * near[o + 12] + y * near[o + 13] + z * near[o + 14], half[0], half[1], half[2]) < radius + room) return true;
    }
    return false;
  };
}

/** The machines whose chains stand together (`kinds.together`): each chain's kind and radius and its place in the machine, how many of them the slab holds, and how far one reaches. */
function machinesIn(env, { rows, columns, together = [], nucleoid }, radii, share) {
  const { nm, slab, cut, body } = env, side = columns.indexOf("side"), of = new Map(rows.map((row, index) => [row[0], index]));
  return together.map((item) => {
    const chains = item.chains.map(([name, ...at]) => ({ kind: of.get(name), at: new THREE.Vector3(...at).multiplyScalar(nm), radius: radii[of.get(name)] })), where = rows[chains[0].kind][side];
    const core = nucleoid?.inside.includes(item.id) ? nucleoidOf(env) : null, inCell = (item.copies * body.volume) / nm ** 3 / share.volume; // in the cell drawn, as dense as in the one counted
    const wanted = Math.round(core ? (inCell * core.section(cut - slab / 2) * slab) / core.volume : item.copies * share[PLACE[where]]);
    return { ...item, chains, where, core, wanted, placed: 0, up: item.up && new THREE.Vector3(...item.up), reach: Math.max(...chains.map(({ at, radius }) => at.length() + radius)) };
  }).sort((a, b) => b.reach - a.reach);
}

/**
 * The proteins of the slab, as arrays: `at` (x, y, z and radius of each, in the cell's frame), `kind` (the row of `kinds.rows`), and of each side
 * how many the slab holds (`wanted`) and how many found room (`placed`). By lot within each place, in proportion to the copies, as
 * proteinsByKind draws them. None meets another or a ribosome, but for the chains of one machine: those that a published structure holds
 * together stand first, each chain at its middle there (`machines`; `machine`, for each protein, which of them it is of, from 1), the
 * machine's middle in the slab. The copies left over stand singly.
 */
export function* proteinsInMany(env, kinds, ribosomes, taken = []) {
  const { nm, slab, outline, inside, cut } = env, random = seeded(5101), share = slabOf(env);
  const [copies, length, side] = ["copies", "length", "side"].map((name) => kinds.columns.indexOf(name)), { rows } = kinds;
  const radii = Float64Array.from(rows, (row) => (acrossOf(row[length]) / 2) * nm), most = Math.max(...radii, ...taken.map((ball) => ball.radius));
  const machines = machinesIn(env, kinds, radii, share), left = Float64Array.from(rows, (row) => row[copies]);
  for (const { chains, copies: many } of machines) for (const chain of chains) left[chain.kind] = Math.max(0, left[chain.kind] - many);
  // How many stand in each place, and which kinds: a lot for each, the kinds then the largest first.
  const wanted = {}, lots = [];
  let all = machines.reduce((sum, item) => sum + item.wanted * item.chains.length, 0);
  for (const where of ORDER) {
    const own = rows.flatMap((row, index) => (row[side] === where ? [index] : [])), upTo = new Float64Array(own.length), drawn = new Uint32Array(own.length);
    let sum = 0;
    own.forEach((index, at) => (upTo[at] = sum += left[index]));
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
  // A flat grid of squares half as wide as the largest is across: the slab is hardly deeper than that. Each square's first ball, and each ball's next.
  const room = all + taken.length, at = new Float32Array(4 * room), kind = new Uint16Array(all), machine = new Uint8Array(all), next = new Int32Array(room).fill(-1);
  const reach = outline.widest + (share.outerAt + share.outerHalf) * nm + 3 * most, side_ = most * 1.0001, across = Math.ceil((2 * reach) / side_) + 1, first = new Int32Array(across * across).fill(-1);
  const square = (value) => Math.floor((value + reach) / side_);
  let count = 0;
  const put = (x, y, z, radius, index) => {
    const o = 4 * index;
    (at[o] = x), (at[o + 1] = y), (at[o + 2] = z), (at[o + 3] = radius);
    const own = square(x) * across + square(z);
    next[index] = first[own];
    first[own] = index;
  };
  taken.forEach((ball, index) => put(ball.position.x, ball.position.y, ball.position.z, ball.radius, all + index));
  const free = (x, y, z, radius) => {
    const near = radius + most, right = square(x + near), front = square(z + near); // where one that meets it can have its middle
    for (let a = square(x - near); a <= right; a++) for (let b = square(z - near); b <= front; b++) {
      for (let other = first[a * across + b]; other >= 0; other = next[other]) {
        const o = 4 * other, dx = at[o] - x, dy = at[o + 1] - y, dz = at[o + 2] - z, apart = at[o + 3] + radius;
        if (dx * dx + dy * dy + dz * dz < apart * apart) return false;
      }
    }
    return true;
  };
  const meets = yield* among(ribosomes, env.ribosome, nm, most, 0.8 * nm), point = new THREE.Vector3();
  const { half, outerAt, outerHalf } = share, far = outerAt - outerHalf;
  /** How far out from the cell membrane's middle one of this radius stands, for each place but the inside. */
  const out = {
    in: () => 0,
    between: (radius) => half * nm + radius + random() * Math.max(0, (far - half) * nm - 2 * radius),
    "on outer": (radius) => far * nm - radius * 0.8,
    outer: () => outerAt * nm,
    outside: (radius) => (outerAt + outerHalf) * nm + radius * 0.6,
  };
  // The outer membrane is nearly full, and most places tried there are taken: told by how far along the outline and how deep a ball stands, before
  // its place is worked out. Two balls are no farther apart than those two steps say, each a little stretched (FARTHER): so none is refused that had room.
  const strip = 2 * most * FARTHER, strips = Array.from({ length: Math.ceil(outline.length / strip) + 1 }, () => []);
  const stands = (s, y, radius) => strips[Math.min(strips.length - 1, Math.max(0, Math.floor(s / strip)))].push(s, y, radius);
  const under = (s, y, radius) => {
    const own = Math.floor(s / strip);
    for (let a = Math.max(0, own - 1); a <= own + 1 && a < strips.length; a++) {
      const list = strips[a];
      for (let k = 0; k < list.length; k += 3) if (((list[k] - s) ** 2 + (list[k + 1] - y) ** 2) * FARTHER ** 2 < (list[k + 2] + radius) ** 2) return true;
    }
    return false;
  };
  const placed = Object.fromEntries(ORDER.map((where) => [where, 0]));
  let steps = 0; // how many places were tried
  let along = 0; // how far along the outline the last place in a membrane was tried
  const balls = [], normal = new THREE.Vector3(), edge = new THREE.Vector3(), spin = new THREE.Quaternion();
  for (const [which, item] of machines.entries()) {
    for (let one = 0; one < item.wanted; one++) {
      for (let guard = 0; guard < TRIES.outer; guard++) {
        if (++steps % PIECE === 0) yield;
        const y = cut - random() * slab, turn = turned(random);
        if (item.up) {
          const s = (along = random() * outline.length), offset = out[item.where](0);
          let shift = offset + inside(outline.spot(s, 0, y));
          shift += offset + inside(outline.spot(s, shift, y));
          point.copy(outline.spot(s, shift, y));
          // The way out of the membrane here: along the outline's, leaning as the membrane does deeper in the slab.
          normal.copy(outline.spot(s, shift + nm, y)).sub(point).normalize();
          const deep = inside(point), over = inside(edge.copy(normal).multiplyScalar(nm).add(point)) - deep, up = inside(edge.copy(point).setY(point.y + nm)) - deep;
          normal.multiplyScalar(-over).setY(-up).normalize();
          turn.setFromUnitVectors(item.up, normal).multiply(spin.setFromAxisAngle(item.up, random() * 2 * Math.PI));
        } else {
          point.set((random() * 2 - 1) * outline.widest, y, (random() * 2 - 1) * outline.apothem);
          if ((item.core && !item.core.holds(point)) || inside(point) < item.reach + half * nm) continue;
        }
        item.chains.forEach((chain, index) => (balls[index] ??= new THREE.Vector3()).copy(chain.at).applyQuaternion(turn).add(point));
        // In a membrane it stands wholly in the slab, as the others there; inside, no farther above the cut than a ribosome may.
        const fits = item.chains.every(({ radius }, index) => {
          const { x, y: high, z } = balls[index];
          return (item.up ? high + radius <= cut && high - radius >= cut - slab : high + radius <= cut + PROUD * item.reach) && free(x, high, z, radius) && (item.up || !meets(balls[index], radius));
        });
        if (!fits) continue;
        if (item.where === "outer") edge.copy(outline.spot(along + nm, 0, point.y)).sub(outline.spot(along, 0, point.y)).normalize();
        item.chains.forEach((chain, index) => {
          if (item.where === "outer") stands(along + normal.copy(balls[index]).sub(point).dot(edge), balls[index].y, chain.radius);
          put(balls[index].x, balls[index].y, balls[index].z, chain.radius, count);
          machine[count] = which + 1;
          kind[count++] = chain.kind;
          placed[rows[chain.kind][side]] += 1;
        });
        item.placed += 1;
        break;
      }
    }
    for (const chain of item.chains) wanted[rows[chain.kind][side]] += item.wanted;
    yield;
  }
  // One protein by itself: a place is tried until one is free, or it is given up. A plain function, for what runs in a generator's own body is not made fast.
  let due = false; // whether so much was tried that the page is to have its turn
  const seat = (where, away, index, radius, tries) => {
    for (let guard = 0; guard < tries; guard++) {
      if (++steps % PIECE === 0) due = true;
      const y = cut - radius - random() * Math.max(0, slab - 2 * radius);
      if (away) {
        // The outline is the cut's; the membrane runs a little outside it deeper in the slab, and leans: `inside` says how far off it a point is, and the second step meets it.
        const s = (along = random() * outline.length), offset = away(radius);
        if (where === "outer" && under(s, y, radius)) continue;
        let shift = offset + inside(outline.spot(s, 0, y));
        shift += offset + inside(outline.spot(s, shift, y));
        point.copy(outline.spot(s, shift, y));
      } else point.set((random() * 2 - 1) * outline.widest, y, (random() * 2 - 1) * outline.apothem);
      if (!free(point.x, point.y, point.z, radius) || (!away && (inside(point) < radius + half * nm || meets(point, radius)))) continue; // the cheapest question first
      if (where === "outer") stands(along, y, radius);
      put(point.x, point.y, point.z, radius, count);
      kind[count++] = index;
      return;
    }
  };
  for (const { where, list } of lots) {
    const before = count;
    for (const [index, many] of list) {
      for (let one = 0; one < many; one++) {
        seat(where, out[where], index, radii[index], TRIES[where] ?? ELSE);
        if (due) due = yield;
      }
      yield;
    }
    placed[where] += count - before;
  }
  return { at: at.slice(0, 4 * count), kind: kind.slice(0, count), machine: machine.slice(0, count), machines, count, wanted, placed, share, steps };
}
