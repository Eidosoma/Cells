// The dividing egg as a tree of flat cuts: each division is one plane through its cell, so that a place is in one cell at every age, on the egg's skin and within it.
// The first five go as the paper says (Zahn 2022: right and left halves; back and belly halves; an upper and a lower tier; sixteen; four rows of eight). After that a
// cell is cut across its longest way, through the middle of what it holds. What is held lies denser above, so that the cells there come out smaller, and none of
// it lies in the hollow once that is there. Their places and sizes are the picture's: no cell here is a measured one.
//
// Places are shares of the ball's radius in the forms' own way round: the snout's side (-x) is the animal pole, +y the back, z the sides.

const { hypot, sqrt, sin, cos, PI } = Math;
export const DIVISIONS = 12;
/** The hollow: its middle and its half widths, up being toward the animal pole. */
export const HOLLOW = { up: 0.34, half: [0.47, 0.6, 0.6] };
const inHollow = (x, y, z) => ((-x - HOLLOW.up) / HOLLOW.half[0]) ** 2 + (y / HOLLOW.half[1]) ** 2 + (z / HOLLOW.half[2]) ** 2 < 1;

/** The cuts, four numbers each (the way it faces, how far from the middle), the children of cut i being 2i and 2i + 1: on the side it faces away from, and on the side it faces. */
export function cutsOf({ points = 240_000, seed = 11, many = DIVISIONS } = {}) {
  let state = seed; const rnd = () => ((state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 4294967296), wobble = (much) => (rnd() - 0.5) * 2 * much;
  const P = new Float32Array(3 * points), size = (up) => 1 + 1.15 / (1 + Math.exp((up + 0.05) * 5)); // a cell below is about twice as wide as one above
  for (let i = 0; i < points; ) { const x = 2 * rnd() - 1, y = 2 * rnd() - 1, z = 2 * rnd() - 1; if (x * x + y * y + z * z >= 1 || rnd() > size(-x) ** -3) continue; P[3 * i] = x; P[3 * i + 1] = y; P[3 * i + 2] = z; i++; }
  const cuts = new Float32Array(4 * 2 ** many), order = Uint32Array.from({ length: points }, (_, i) => i), way = new Float32Array(points);
  const unit = (v) => { const l = hypot(...v); return v.map((c) => c / l); };
  const longest = (from, to) => {
    let mx = 0, my = 0, mz = 0; const n = to - from; for (let k = from; k < to; k++) { const i = 3 * order[k]; mx += P[i]; my += P[i + 1]; mz += P[i + 2]; } mx /= n; my /= n; mz /= n;
    let [a, b, c, d, e, f] = [0, 0, 0, 0, 0, 0]; for (let k = from; k < to; k++) { const i = 3 * order[k], x = P[i] - mx, y = P[i + 1] - my, z = P[i + 2] - mz; a += x * x; b += x * y; c += x * z; d += y * y; e += y * z; f += z * z; }
    let v = [1, 0.7, 0.4]; for (let k = 0; k < 24; k++) v = unit([a * v[0] + b * v[1] + c * v[2] + 1e-12, b * v[0] + d * v[1] + e * v[2], c * v[0] + e * v[1] + f * v[2]]);
    return v;
  };
  const cut = (node, from, to, g) => {
    if (g >= many || to - from < 2) return;
    // What lies in the hollow counts no more once there is one.
    if (g === 6) { let end = to; for (let k = from; k < end; ) { const i = 3 * order[k]; if (inHollow(P[i], P[i + 1], P[i + 2])) { end--; [order[k], order[end]] = [order[end], order[k]]; } else k++; } if (end - from > 40) to = end; }
    let n, d = null;
    const turn = (angle) => [0, cos(angle), sin(angle)];
    if (g === 0) n = [wobble(0.03), wobble(0.03), 1];
    else if (g === 1) n = [wobble(0.05), 1, wobble(0.05)];
    else if (g === 2) (n = [-1, wobble(0.06), wobble(0.06)]), (d = 0.2 + wobble(0.03));
    else if (g === 3) { let my = 0, mz = 0; for (let k = from; k < to; k++) { const i = 3 * order[k]; my += P[i + 1]; mz += P[i + 2]; } n = turn(Math.atan2(mz, my) + PI / 2 + wobble(0.13)); n[0] = wobble(0.1); }
    else if (g === 4) { let up = 0; for (let k = from; k < to; k++) up -= P[3 * order[k]]; (n = [-1, wobble(0.16), wobble(0.16)]), (d = up / (to - from) > 0.2 ? 0.6 + wobble(0.05) : -0.26 + wobble(0.06)); }
    else { n = longest(from, to); n = unit(n.map((c) => c + wobble(0.22))); }
    n = unit(n);
    for (let k = from; k < to; k++) { const i = 3 * order[k]; way[order[k]] = P[i] * n[0] + P[i + 1] * n[1] + P[i + 2] * n[2]; }
    const part = order.subarray(from, to).sort((a, b) => way[a] - way[b]);
    let half;
    if (d === null) { half = part.length >> 1; d = (way[part[half - 1]] + way[part[half]]) / 2 + (g > 4 ? wobble(0.06) * (way[part[part.length - 1]] - way[part[0]]) : 0); }
    half = part.findIndex((i) => way[i] > d); if (half <= 0 || half >= part.length) half = part.length >> 1;
    cuts.set([...n, d], 4 * node);
    cut(2 * node, from, from + half, g + 1); cut(2 * node + 1, from + half, to, g + 1);
  };
  cut(1, 0, points, 0);
  return cuts;
}
/** The cuts as whole numbers of 16 bits: the file's. */
export const packedCuts = (cuts) => Int16Array.from(cuts, (v) => Math.round(v * 32000));
void sqrt;
