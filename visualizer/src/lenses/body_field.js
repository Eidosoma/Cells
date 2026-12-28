// The surface of an organ or a body as one skin: a species' forms, lofts along a middle
// line, balls and rods, joined softly where they meet.
//
// Every form gives, at any place, about how far that place is from its surface (below nought inside). The least of these is
// the distance to all of them together, and taken softly (`join`) it is one surface with no seam: the shoulder where an arm
// meets a trunk. `Skin.mesh` walks that distance on a grid as fine as it is asked for and gives a mesh with, at each point,
// the way the surface faces, how shut in it is by the rest (`shade`) and how thin the body is behind it (`thin`): worked out
// once, so that they cost a frame nothing. The same numbers give a coarse mesh and a fine one: nothing moves between them.
//
// Nothing here belongs to a species, and nothing here is simulated. No three.js, so that it can be measured alone.

const { min, max, abs, sqrt, hypot, sign, pow, floor, ceil, round } = Math;
const mix = (a, b, t) => a + (b - a) * t;
const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const l = hypot(...a) || 1; return a.map((v) => v / l); };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** A point's worth of a curve through many: a Catmull-Rom spline whose tangents never pass a neighbour's value (so a width never swells past what was given). */
function spline(rows, each) {
  const n = rows.length, wide = rows[0].length, out = [];
  if (n < 3 || each < 2) return rows.map((row) => [...row]);
  const far = rows.map((row, i) => (i ? hypot(row[0] - rows[i - 1][0], row[1] - rows[i - 1][1], row[2] - rows[i - 1][2]) || 1e-9 : 0));
  const slope = rows.map((_, i) => Array.from({ length: wide }, (_, c) => {
    if (i === 0) return (rows[1][c] - rows[0][c]) / far[1];
    if (i === n - 1) return (rows[n - 1][c] - rows[n - 2][c]) / far[n - 1];
    const a = (rows[i][c] - rows[i - 1][c]) / far[i], b = (rows[i + 1][c] - rows[i][c]) / far[i + 1];
    if (c < 3) return (a * far[i + 1] + b * far[i]) / (far[i] + far[i + 1]);
    return a * b <= 0 ? 0 : (2 * a * b) / (a + b); // widths: held between their neighbours
  }));
  for (let i = 0; i + 1 < n; i++) {
    const h = far[i + 1];
    for (let k = 0; k < each; k++) {
      const t = k / each, t2 = t * t, t3 = t2 * t;
      out.push(rows[i].map((v, c) => (2 * t3 - 3 * t2 + 1) * v + (t3 - 2 * t2 + t) * h * slope[i][c] + (3 * t2 - 2 * t3) * rows[i + 1][c] + (t3 - t2) * h * slope[i + 1][c]));
    }
  }
  out.push([...rows[n - 1]]);
  return out;
}

const STEP = 14; // numbers for one station: place 3, across 3, up 3, half width, half height up and down, way along

/**
 * A loft: stations [x, y, z, half width, half height up, half height down] along a middle line. `up`: which way is up across it
 * (a direction, or "level" for the world's up with a level side, as the outlines are drawn); `square`: 2 an ellipse, more a
 * rounder box; `open`: its ends are cut flat ("end": the last alone), else rounded; `from`: the way along at its start.
 */
function loftOf({ stations, up = null, square = 2, open = false, smooth: each = 4, from = 0, turn = null }) {
  const rows = spline(stations.map(([x, y, z, w, h = w, d = h]) => [x, y, z, w, h, d]), each), n = rows.length, data = new Float64Array(n * STEP);
  let way = from, middle = [0, 0, 0], reach = 0;
  for (let i = 0; i < n; i++) {
    const a = rows[max(0, i - 1)], b = rows[min(n - 1, i + 1)], at = i * STEP;
    let run = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    if (hypot(...run) < 1e-12) run = [1, 0, 0];
    run = unit(run);
    let high = Array.isArray(up?.[0]) ? mixWays(up, i / (n - 1)) : Array.isArray(up) ? up : [0, 1, 0], side = cross(run, high);
    if (hypot(...side) < 1e-6) side = cross(run, [0, 0, 1]);
    side = unit(side);
    if (up === "level") high = [0, 1, 0];
    else high = unit(cross(side, run));
    if (turn) { const t = turn * (i / (n - 1)), c = Math.cos(t), s = Math.sin(t), s0 = side, h0 = high; side = s0.map((v, k) => v * c + h0[k] * s); high = h0.map((v, k) => v * c - s0[k] * s); }
    if (i) way += hypot(rows[i][0] - rows[i - 1][0], rows[i][1] - rows[i - 1][1], rows[i][2] - rows[i - 1][2]);
    data.set([rows[i][0], rows[i][1], rows[i][2], ...side, ...high, rows[i][3], rows[i][4], rows[i][5], way], at);
    middle = middle.map((v, k) => v + rows[i][k] / n);
  }
  let least = Infinity;
  for (let i = 0; i < n; i++) {
    reach = max(reach, hypot(rows[i][0] - middle[0], rows[i][1] - middle[1], rows[i][2] - middle[2]) + max(rows[i][3], rows[i][4], rows[i][5]));
    if (rows[i][3] > 0) least = min(least, rows[i][3], rows[i][4], rows[i][5]);
  }
  return { type: 0, data, n, square, open, middle, reach, least, round: square === 2 };
}
const mixWays = (ways, t) => { const at = t * (ways.length - 1), i = min(ways.length - 2, floor(at)), k = at - i; return ways[i].map((v, c) => mix(v, ways[i + 1][c], k)); };

/** A ball: its middle, its three half widths, and how it is turned (angles about x, y and z, in degrees, in that order). */
function ballOf({ at, size, turn = [0, 0, 0], square = 2 }) {
  const [a, b, c] = turn.map((deg) => (deg * Math.PI) / 180), [ca, sa, cb, sb, cc, sc] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b), Math.cos(c), Math.sin(c)];
  // Rows of the turn back: R = Rz Ry Rx, and these are its columns.
  const rows = [cc * cb, sc * cb, -sb, cc * sb * sa - sc * ca, sc * sb * sa + cc * ca, cb * sa, cc * sb * ca + sc * sa, sc * sb * ca - cc * sa, cb * ca];
  const half = typeof size === "number" ? [size, size, size] : size;
  return { type: 1, at, rows, half, square, middle: at, reach: max(...half) * (square > 2 ? 1.3 : 1), least: min(...half) };
}

/** What a place is to a loft: how far, and (in `told`) the way along and the turn round of the point nearest to it. */
const told = { along: 0, turn: 0 };
function loftAt(loft, x, y, z, lo, hi) {
  const { data, n, square } = loft;
  let best = Infinity, seg = lo, share = 0;
  for (let i = lo; i < hi; i++) {
    const p = i * STEP, q = p + STEP, dx = data[q] - data[p], dy = data[q + 1] - data[p + 1], dz = data[q + 2] - data[p + 2], vx = x - data[p], vy = y - data[p + 1], vz = z - data[p + 2];
    const long = dx * dx + dy * dy + dz * dz, raw = long > 0 ? (vx * dx + vy * dy + vz * dz) / long : 0, t = raw < 0 ? 0 : raw > 1 ? 1 : raw;
    const ex = vx - t * dx, ey = vy - t * dy, ez = vz - t * dz, far = ex * ex + ey * ey + ez * ez;
    if (far < best) (best = far), (seg = i), (share = t);
  }
  const p = seg * STEP, q = p + STEP, t = share, at = (k) => data[p + k] + (data[q + k] - data[p + k]) * t;
  const vx = x - at(0), vy = y - at(1), vz = z - at(2);
  let a = vx * at(3) + vy * at(4) + vz * at(5), b = vx * at(6) + vy * at(7) + vz * at(8);
  const w = max(at(9), 1e-6 * loft.reach), h = max(b >= 0 ? at(10) : at(11), 1e-6 * loft.reach);
  told.along = at(12);
  told.turn = Math.atan2(b / h, a / w);
  // An end cut flat: how far the place is past the cut, along the way the middle line runs there. Inside, the cut is a surface like the wall.
  const first = seg === 0 && (n > 2 || t < 0.5);
  if (loft.open && (seg === 0 || seg === n - 2) && !(first && loft.open === "end")) {
    const [ox, oy, oz] = first ? [data[0], data[1], data[2]] : [data[q], data[q + 1], data[q + 2]], dx = data[q] - data[p], dy = data[q + 1] - data[p + 1], dz = data[q + 2] - data[p + 2];
    const past = (((x - ox) * dx + (y - oy) * dy + (z - oz) * dz) / (hypot(dx, dy, dz) || 1)) * (first ? -1 : 1);
    if (past > -max(w, h)) { const side = section(a, b, w, h, square); return side > 0 && past > 0 ? hypot(side, past) : max(side, past); }
  }
  const over = sqrt(max(0, vx * vx + vy * vy + vz * vz - a * a - b * b)), end = (seg === 0 && t === 0) || (seg === n - 2 && t === 1);
  if (end && over > 1e-9 * loft.reach) {
    const cap = min(w, h), flat = section(a, b, w, h, square), k = hypot(a / w, b / h, over / cap), g = hypot(a / (w * w), b / (h * h), over / (cap * cap));
    return square === 2 ? (g > 0 ? (k * (k - 1)) / g : -cap) : flat > 0 ? hypot(flat, over) : over;
  }
  if (!end && over > 0) { const l = hypot(a, b) || 1, more = sqrt(l * l + over * over) / l; a *= more; b *= more; }
  return section(a, b, w, h, square);
}
function section(a, b, w, h, n) {
  const u = abs(a) / w, v = abs(b) / h;
  if (n === 2) { const k = hypot(u, v), g = hypot(u / w, v / h); return g > 1e-30 ? (k * (k - 1)) / g : -min(w, h); }
  const k = pow(pow(u, n) + pow(v, n), 1 / n);
  if (k < 1e-6) return -min(w, h);
  const g = hypot(pow(u / k, n - 1) / w, pow(v / k, n - 1) / h);
  return (k - 1) / g;
}
function ballAt(ball, x, y, z) {
  const { rows: r, half: [a, b, c], at, square: n } = ball, vx = x - at[0], vy = y - at[1], vz = z - at[2];
  const u = (vx * r[0] + vy * r[1] + vz * r[2]) / a, v = (vx * r[3] + vy * r[4] + vz * r[5]) / b, w = (vx * r[6] + vy * r[7] + vz * r[8]) / c;
  told.along = u * a;
  told.turn = Math.atan2(v, w);
  if (n === 2) { const k = hypot(u, v, w), g = hypot(u / a, v / b, w / c); return g > 1e-30 ? (k * (k - 1)) / g : -min(a, b, c); }
  const k = pow(pow(abs(u), n) + pow(abs(v), n) + pow(abs(w), n), 1 / n);
  if (k < 1e-6) return -min(a, b, c);
  return (k - 1) / hypot(pow(abs(u) / k, n - 1) / a, pow(abs(v) / k, n - 1) / b, pow(abs(w) / k, n - 1) / c);
}

/** The lesser of two distances, softly: where they are within `k` of each other the join is filled. */
const least = (a, b, k) => { if (k <= 0) return min(a, b); const h = max(k - abs(a - b), 0) / k; return min(a, b) - (h * h * h * k) / 6; };

/**
 * One skin: its forms in order. Each form: { loft | ball | rod, join, carve, groove, ridge, wide, paint }.
 *   join     how far the form melts into those before it (the file's units)
 *   carve    true: taken away from what is there, not added
 *   groove   the form is a line pressed into the skin so deep, `wide` across; `ridge` raises it instead
 * `shades`: forms that are no part of the skin and only shut light out of it, for what stands on it and is drawn by itself.
 *   paint    the form changes no shape: it marks the skin within it, `soft` across its edge (told apart by the finish)
 */
export class Skin {
  constructor(forms, { join = 0, shades = [] } = {}) {
    const read = (form) => {
      const shape = form.ball ? ballOf(form.ball) : loftOf(form.loft ?? form.rod);
      return { ...shape, join: form.join ?? join, carve: Boolean(form.carve), press: form.groove ? form.groove : form.ridge ? -form.ridge : 0, wide: form.wide ?? 0, paint: form.paint ?? 0, soft: form.soft ?? 0, name: form.name ?? null };
    };
    this.parts = forms.map(read);
    this.solid = this.parts.filter((part) => !part.paint);
    this.paints = this.parts.filter((part) => part.paint);
    this.casting = [...this.solid, ...shades.map(read)]; // what shuts light out of a place: also what stands on this skin and is drawn by itself
    const box = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] };
    const take = (at, r) => at.forEach((v, k) => ((box.min[k] = min(box.min[k], v - r)), (box.max[k] = max(box.max[k], v + r))));
    for (const part of this.solid.filter((one) => !one.carve && !one.press)) {
      if (part.type === 1) take(part.at, part.reach);
      else for (let i = 0; i < part.n; i++) { const p = i * STEP; take([part.data[p], part.data[p + 1], part.data[p + 2]], max(part.data[p + 9], part.data[p + 10], part.data[p + 11])); }
    }
    this.box = box;
    this.size = max(...box.max.map((v, k) => v - box.min[k]));
    this.everything = this.solid.map((part) => ({ part, lo: 0, hi: part.n - 1 }));
    // The way along runs on from one form to the next: a limb begins where the body it stands on has got to.
    this.solid.forEach((part, index) => {
      if (!index || part.type === 1 || part.press || part.carve) return;
      const before = this.wayAt(part.data[0], part.data[1], part.data[2], index), start = part.data[12];
      for (let i = 0; i < part.n; i++) part.data[i * STEP + 12] += before - start;
    });
  }

  wayAt(x, y, z, until) {
    let best = Infinity, way = 0;
    for (const part of this.solid.slice(0, until)) {
      if (part.type === 1 || part.press || part.carve) continue;
      const d = loftAt(part, x, y, z, 0, part.n - 1);
      if (d < best) (best = d), (way = told.along);
    }
    return way;
  }

  /** The forms that count for places within `radius` of a middle, as long as what is asked is no farther from the surface than `most`. */
  near(x, y, z, radius, most, parts = this.solid) {
    const list = [];
    for (const part of parts) {
      const far = hypot(x - part.middle[0], y - part.middle[1], z - part.middle[2]) - part.reach, room = radius + most + part.join + part.wide;
      if (far > room) continue;
      if (part.type === 1) { list.push({ part, lo: 0, hi: 0 }); continue; }
      // Of a loft, only the stretch that can hold the nearest point.
      const { data, n } = part;
      let nearest = Infinity;
      const gaps = new Float64Array(n);
      for (let i = 0; i < n; i++) { const p = i * STEP; gaps[i] = hypot(x - data[p], y - data[p + 1], z - data[p + 2]); nearest = min(nearest, gaps[i]); }
      let lo = n, hi = -1, wide = 0;
      const step = part.stride ??= Array.from({ length: n - 1 }, (_, i) => hypot(data[(i + 1) * STEP] - data[i * STEP], data[(i + 1) * STEP + 1] - data[i * STEP + 1], data[(i + 1) * STEP + 2] - data[i * STEP + 2])).reduce((a, b) => max(a, b), 0);
      for (let i = 0; i < n; i++) if (gaps[i] <= nearest + 2 * radius + step) { lo = min(lo, i); hi = max(hi, i); const p = i * STEP; wide = max(wide, data[p + 9], data[p + 10], data[p + 11]); }
      if (nearest - step - wide > room) continue;
      list.push({ part, lo: max(0, lo - 1), hi: min(n - 1, hi + 1) });
    }
    return list;
  }

  /** About how far a place is from the skin: below nought inside. With `list` from `near`, only those forms are asked. */
  at(x, y, z, list = this.everything) {
    let d = Infinity, best = Infinity, along = 0, turn = 0, line = false; // the way along is a loft's where there is one: a ball on a limb takes the limb's
    for (const { part, lo, hi } of list) {
      // A form that cannot reach this place, by the ball it lies in, is not asked.
      const m = part.middle, least_ = sqrt((x - m[0]) * (x - m[0]) + (y - m[1]) * (y - m[1]) + (z - m[2]) * (z - m[2])) - part.reach;
      if (part.press ? least_ > part.wide : part.carve ? least_ > part.join - d : least_ > d + part.join) continue;
      const own = part.type === 1 ? ballAt(part, x, y, z) : loftAt(part, x, y, z, lo, hi);
      if (part.press) { const s = clamp(1 - max(0, own) / part.wide, 0, 1); d += part.press * s * s * s * (10 - 15 * s + 6 * s * s); continue; } // it runs out into the skin without a bend, which glass and a gloss would show
      if (part.carve) { d = -least(-d, own, part.join); continue; }
      if (part.type === 0 ? !line || own < best : !line && own < best) (best = own), (along = told.along), (turn = told.turn), (line = part.type === 0);
      d = d === Infinity ? own : least(d, own, part.join);
    }
    this.along = along;
    this.turn = turn;
    return d;
  }

  /** How open to the light a place is that faces this way, 1 for wholly: what stands within `far` of it, of `list` (from `near`, of `casting`). */
  openAt(x, y, z, gx, gy, gz, far, list = this.everything) {
    let shut = 0, weight = 0;
    for (let s = 1; s <= 4; s++) { const off = (far * s * s) / 16, w = 1 / (0.6 + s); shut += w * clamp((off - this.at(x + gx * off, y + gy * off, z + gz * off, list)) / off, 0, 1.4); weight += w; }
    return 1 - clamp(shut / weight, 0, 1);
  }

  /** The height of the skin under a place, seen from above: where the sheet of cells lies on it. */
  heightAt(x, z) {
    const { min: lo, max: hi } = this.box, step = (hi[1] - lo[1]) / 200;
    let y = hi[1] + step;
    while (y > lo[1] && this.at(x, y, z) > 0) y -= step;
    let a = y + step, b = y;
    for (let k = 0; k < 30; k++) { const m = (a + b) / 2; if (this.at(x, m, z) > 0) a = m; else b = m; }
    return (a + b) / 2;
  }

  /**
   * The skin as a mesh. `cells`: how many steps of the grid its longest side takes; `fine`: stretches of an axis where the steps are shorter, as
   * { x: [[from, to, share of the step], …] }, for a hand or a face (the grid stays one grid: no seam). `reach`: how far off a thing shuts light
   * out, as a share of its size; `through`: how deep light gets into it, likewise.
   */
  mesh({ cells = 120, reach = 0.05, through = 0.03, fine = {} } = {}) {
    const { box } = this, h = this.size / cells, COARSE = 4, stepAt = (list, at) => h * list.reduce((least, [from, to, share]) => min(least, share + (1 - share) * smooth(0, 5 * h, max(from - at, at - to))), 1);
    // The places of the grid along each axis: steps of h, shorter in the stretches named.
    const [X, Y, Z] = [0, 1, 2].map((axis) => {
      const list = fine["xyz"[axis]] ?? [], out = [box.min[axis] - 2 * stepAt(list, box.min[axis])], end = box.max[axis] + 2 * stepAt(list, box.max[axis]);
      while (out[out.length - 1] < end || (out.length - 1) % COARSE) out.push(out[out.length - 1] + stepAt(list, out[out.length - 1]));
      return Float64Array.from(out);
    });
    const [nx, ny, nz] = [X, Y, Z].map((line) => line.length), value = new Float32Array(nx * ny * nz).fill(1e9), index = (i, j, k) => (k * ny + j) * nx + i;
    // First every fourth place; then, where the skin passes near, all between.
    const cx = (nx - 1) / COARSE, cy = (ny - 1) / COARSE, cz = (nz - 1) / COARSE, rough = new Float32Array((cx + 1) * (cy + 1) * (cz + 1)), at = (i, j, k) => (k * (cy + 1) + j) * (cx + 1) + i;
    for (let k = 0; k <= cz; k++) for (let j = 0; j <= cy; j++) for (let i = 0; i <= cx; i++) rough[at(i, j, k)] = this.at(X[i * COARSE], Y[j * COARSE], Z[k * COARSE]);
    const blocks = [];
    for (let k = 0; k < cz; k++) for (let j = 0; j < cy; j++) for (let i = 0; i < cx; i++) {
      const lo3 = [X[i * COARSE], Y[j * COARSE], Z[k * COARSE]], hi3 = [X[(i + 1) * COARSE], Y[(j + 1) * COARSE], Z[(k + 1) * COARSE]], radius = hypot(hi3[0] - lo3[0], hi3[1] - lo3[1], hi3[2] - lo3[2]) / 2;
      let lo = Infinity, hi = -Infinity;
      for (let c = 0; c < 8; c++) { const v = rough[at(i + (c & 1), j + ((c >> 1) & 1), k + (c >> 2))]; lo = min(lo, v); hi = max(hi, v); }
      if (lo > 1.6 * radius || hi < -1.6 * radius) continue;
      const list = this.near(...lo3.map((v, a) => (v + hi3[a]) / 2), radius, 2 * radius);
      list.radius = radius;
      blocks.push([i, j, k, list]);
      for (let c = 0; c <= COARSE; c++) for (let b = 0; b <= COARSE; b++) for (let a = 0; a <= COARSE; a++) {
        const I = i * COARSE + a, J = j * COARSE + b, K = k * COARSE + c, to = index(I, J, K);
        if (value[to] > 9e8) value[to] = this.at(X[I], Y[J], Z[K], list);
      }
    }
    // One point for each small cube the skin passes through, at the middle of where it crosses the cube's edges.
    const point = new Map(), places = [], lists = [], steps = [];
    for (const [bi, bj, bk, list] of blocks) for (let c = 0; c < COARSE; c++) for (let b = 0; b < COARSE; b++) for (let a = 0; a < COARSE; a++) {
      const i = bi * COARSE + a, j = bj * COARSE + b, k = bk * COARSE + c, v = CORNERS.map(([x, y, z]) => value[index(i + x, j + y, k + z)]);
      let inside = 0;
      for (const one of v) if (one < 0) inside++;
      if (!inside || inside === 8) continue;
      let sx = 0, sy = 0, sz = 0, n = 0;
      for (const [p, q] of EDGES) if ((v[p] < 0) !== (v[q] < 0)) { const t = v[p] / (v[p] - v[q]), P = CORNERS[p], Q = CORNERS[q]; sx += mix(P[0], Q[0], t); sy += mix(P[1], Q[1], t); sz += mix(P[2], Q[2], t); n++; }
      point.set(index(i, j, k), places.length / 3);
      places.push(X[i] + (X[i + 1] - X[i]) * (sx / n), Y[j] + (Y[j + 1] - Y[j]) * (sy / n), Z[k] + (Z[k + 1] - Z[k]) * (sz / n));
      steps.push(min(X[i + 1] - X[i], Y[j + 1] - Y[j], Z[k + 1] - Z[k]));
      lists.push(list);
    }
    const faces = [];
    for (const [bi, bj, bk] of blocks) for (let c = 0; c < COARSE; c++) for (let b = 0; b < COARSE; b++) for (let a = 0; a < COARSE; a++) {
      const i = bi * COARSE + a, j = bj * COARSE + b, k = bk * COARSE + c, here = value[index(i, j, k)] < 0;
      const quad = (there, p, q, r, s) => {
        if (here === there || p === undefined || q === undefined || r === undefined || s === undefined) return;
        if (here) faces.push(p, q, r, p, r, s);
        else faces.push(p, r, q, p, s, r);
      };
      if (j && k) quad(value[index(i + 1, j, k)] < 0, point.get(index(i, j - 1, k - 1)), point.get(index(i, j, k - 1)), point.get(index(i, j, k)), point.get(index(i, j - 1, k)));
      if (i && k) quad(value[index(i, j + 1, k)] < 0, point.get(index(i - 1, j, k - 1)), point.get(index(i - 1, j, k)), point.get(index(i, j, k)), point.get(index(i, j, k - 1)));
      if (i && j) quad(value[index(i, j, k + 1)] < 0, point.get(index(i - 1, j - 1, k)), point.get(index(i, j - 1, k)), point.get(index(i, j, k)), point.get(index(i - 1, j, k)));
    }
    // Each point brought onto the skin itself, with the way the skin faces there; then how shut in it is, and how thin.
    const total = places.length / 3, position = new Float32Array(places), normal = new Float32Array(total * 3), marks = new Float32Array(total * 4), way = new Float32Array(total * 2), size = this.size, far = reach * size, deep = through * size;
    const wide = new Map();
    for (let v = 0; v < total; v++) {
      let [x, y, z] = [places[3 * v], places[3 * v + 1], places[3 * v + 2]], gx = 0, gy = 1, gz = 0;
      const list = lists[v], own = steps[v], e = 0.35 * own;
      for (let turn = 0; turn < 2; turn++) {
        const d = this.at(x, y, z, list);
        gx = this.at(x + e, y, z, list) - this.at(x - e, y, z, list); gy = this.at(x, y + e, z, list) - this.at(x, y - e, z, list); gz = this.at(x, y, z + e, list) - this.at(x, y, z - e, list);
        const g = hypot(gx, gy, gz) || 1, steep = g / (2 * e), go = clamp(d / max(steep, 0.3), -0.6 * own, 0.6 * own);
        gx /= g; gy /= g; gz /= g;
        if (turn < 1) { x -= gx * go; y -= gy * go; z -= gz * go; }
      }
      position.set([x, y, z], 3 * v);
      normal.set([gx, gy, gz], 3 * v);
      this.at(x, y, z, list);
      way.set([this.along, this.turn], 2 * v);
      let all = wide.get(list);
      if (!all) {
        const about = [x, y, z, list.radius * 2 + max(far, deep), max(far, deep)], own = this.near(...about);
        wide.set(list, (all = { own, casting: this.casting.length > this.solid.length ? this.near(...about, this.casting) : own }));
      }
      let thin = 0;
      for (let s = 1; s <= 3; s++) { const off = (deep * s) / 3; thin += clamp((this.at(x - gx * off, y - gy * off, z - gz * off, all.own) + off) / (1.4 * off), 0, 1) / 3; }
      let paint = 0;
      for (const mark of this.paints) { const own = mark.type === 1 ? ballAt(mark, x, y, z) : loftAt(mark, x, y, z, 0, mark.n - 1); paint = max(paint, mark.paint * (1 - smooth(-mark.soft, mark.soft + 1e-9, own))); }
      marks.set([this.openAt(x, y, z, gx, gy, gz, far, all.casting), thin, paint, 0], 4 * v);
    }
    evened(normal, faces);
    return { position, normal, marks, way, index: total > 65535 ? new Uint32Array(faces) : new Uint16Array(faces), triangles: faces.length / 3 };
  }
}
/** The way the skin faces, evened out between places that face almost the same way: a loft's middle line is a row of short straight pieces, and a gloss would show each. A crease stays. */
function evened(normal, faces, turns = 3) {
  for (let turn = 0; turn < turns; turn++) {
    const sum = Float32Array.from(normal);
    for (let f = 0; f < faces.length; f += 3) for (let k = 0; k < 3; k++) {
      const a = 3 * faces[f + k], b = 3 * faces[f + ((k + 1) % 3)];
      const alike = 0.5 * smooth(0.95, 0.995, normal[a] * normal[b] + normal[a + 1] * normal[b + 1] + normal[a + 2] * normal[b + 2]);
      if (alike) for (let c = 0; c < 3; c++) { sum[a + c] += alike * normal[b + c]; sum[b + c] += alike * normal[a + c]; }
    }
    for (let v = 0; v < normal.length; v += 3) { const l = hypot(sum[v], sum[v + 1], sum[v + 2]) || 1; for (let c = 0; c < 3; c++) normal[v + c] = sum[v + c] / l; }
  }
}
const CORNERS = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
const EDGES = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];

export { spline, loftOf, unit, cross, dot, clamp, smooth, mix };
