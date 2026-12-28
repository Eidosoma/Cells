// The heart as a line drawing, for the outline of the human (data/species/shapes/human.json, schema/SPECIES_SHAPES.md), worked out from the heart's own
// forms (heart_forms.mjs) by tools/build_bodies.mjs: the edge of each part as it is seen from the heart's stop, left out where another part stands
// before it, as a plate in an anatomy book is drawn. Every point lies on the heart, so that the drawing holds together when it is turned.

import { Skin, spline } from "../../src/lenses/body_field.js";
import { LINE_PARTS } from "./heart_forms.mjs";

const { hypot, max, min, abs, ceil, round, sqrt, cos, sin, PI } = Math;
const mix = (a, b, t) => a + (b - a) * t;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const l = hypot(...a) || 1; return a.map((v) => v / l); };
const STEP = 0.6, JUMP = 5, SHORT = 12, SMALL = 55; // the grid the heart is looked at on; how far a part's own fold stands off what lies behind it; the shortest line worth drawing, mm; the smallest face, mm²

/** What is seen of the heart along `toward` (from the heart to the eye, in its own frame): the edges between its parts, as lists of places on them. */
function edges(toward) {
  const d = unit(toward), right = unit(cross([0, 1, 0], d)), up = cross(d, right), at = (u, v, w) => [0, 1, 2].map((k) => u * right[k] + v * up[k] + w * d[k]);
  const parts = LINE_PARTS.map(({ forms, ...part }) => { const field = new Skin(forms, { join: 3 }), { min: a, max: b } = field.box, middle = a.map((v, k) => (v + b[k]) / 2), r = hypot(...b.map((v, k) => v - a[k])) / 2; return { ...part, field, r, middle: [right, up, d].map((way) => dot(middle, way)) }; });
  const lo = [0, 1, 2].map((k) => min(...parts.map((part) => part.middle[k] - part.r)) - 3), hi = [0, 1, 2].map((k) => max(...parts.map((part) => part.middle[k] + part.r)) + 3), nu = ceil((hi[0] - lo[0]) / STEP), nv = ceil((hi[1] - lo[1]) / STEP);
  // Which part each line of sight meets first, and how far toward the eye that is.
  const which = new Int8Array(nu * nv).fill(-1), depth = new Float32Array(nu * nv).fill(lo[2]);
  for (let b = 0; b < nv; b++) for (let a = 0; a < nu; a++) parts.forEach(({ field, middle, r }, i) => {
    const u = lo[0] + a * STEP, v = lo[1] + b * STEP, off = r ** 2 - (u - middle[0]) ** 2 - (v - middle[1]) ** 2; if (off <= 0) return;
    for (let w = middle[2] + sqrt(off), end = max(middle[2] - sqrt(off), depth[b * nu + a]); w > end; ) { const f = field.at(...at(u, v, w)); if (f < 0.03) { which[b * nu + a] = i; depth[b * nu + a] = w; return; } w -= max(0.04, 0.8 * f); }
  });
  const cell = (u, v) => max(0, min(nv - 1, round((v - lo[1]) / STEP))) * nu + max(0, min(nu - 1, round((u - lo[0]) / STEP)));
  /** The stretches of a line, places [u, v, depth], that `keep` holds for. */
  const stretches = (line, keep, closed) => {
    const kept = line.map(keep); if (kept.every(Boolean)) return [{ points: thin(line.map((p) => at(...p))), closed }];
    const first = closed ? kept.indexOf(false) : 0, order = line.map((_, k) => (k + first) % line.length), runs = [[]];
    for (const k of order) if (kept[k]) runs.at(-1).push(at(...line[k])); else if (runs.at(-1).length) runs.push([]);
    return runs.filter((run) => run.slice(1).reduce((sum, p, k) => sum + hypot(...p.map((v, c) => v - run[k][c])), 0) > SHORT).map((points) => ({ points: thin(points), closed: false }));
  };
  return parts.map((part, i) => {
    // The part's seen face as a mask, softened a little so that its edge is no staircase, and the line round it.
    let mask = Float32Array.from(which, (v) => (v === i ? 1 : 0));
    for (let k = 0; k < 6; k++) { const from = mask; mask = from.slice(); for (let b = 1; b + 1 < nv; b++) for (let a = 1; a + 1 < nu; a++) { const c = b * nu + a; mask[c] = 0.5 * from[c] + 0.125 * (from[c - 1] + from[c + 1] + from[c - nu] + from[c + nu]); } }
    const paths = around(mask, nu, nv).filter((loop) => abs(loop.reduce((sum, p, k) => sum + p[0] * loop[(k + 1) % loop.length][1] - p[1] * loop[(k + 1) % loop.length][0], 0)) / 2 > SMALL / STEP ** 2).flatMap((loop) => {
      const line = even(loop.map(([a, b]) => [lo[0] + a * STEP, lo[1] + b * STEP]), 3).map(([u, v], k, all) => {
        // What lies on each hand of the line, two steps off it: the nearer of the two is the one whose edge this is.
        const p = all[(k + all.length - 1) % all.length], q = all[(k + 1) % all.length], n = unit([q[1] - p[1], p[0] - q[0]]), [x, y] = [-1, 1].map((s) => cell(u + 2 * STEP * s * n[0], v + 2 * STEP * s * n[1])), [mine, other] = which[x] === i ? [x, y] : [y, x];
        return { place: [u, v, max(depth[mine], depth[other])], other: which[other], nearer: depth[mine] - depth[other] };
      });
      // It is drawn once, by the nearer of the two; between two stretches of one vessel only where the one stands well off the other.
      const drawn = ({ other, nearer }) => other === -1 || (other !== i && (parts[other].of === part.of ? nearer > JUMP : nearer > 1 || (nearer > -1 && other > i)));
      return stretches(even(line.map(({ place }) => place), 8), (_, k) => { const near = [-2, -1, 0, 1, 2].filter((s) => drawn(line[(k + s + line.length) % line.length])).length; return near > 2; }, true);
    });
    const seen = ([u, v, w]) => w > depth[cell(u, v)] - 1.5;
    // An open end that faces the eye shows the near half of its rim as well; one turned away shows no more than the edge already drawn.
    for (const { from, to, r } of part.ends ?? []) {
      const run = unit(to.map((v, k) => v - from[k])); if (dot(run, d) < 0.05) continue;
      const side = unit(cross(run, d)), across = cross(side, run), other = across.map((v) => (dot(across, d) > 0 ? v : -v));
      paths.push(...stretches(Array.from({ length: 19 }, (_, k) => { const t = (k / 18) * PI, p = to.map((v, c) => v + r * (cos(t) * side[c] + sin(t) * other[c])); return [right, up, d].map((way) => dot(p, way)); }), seen, false));
    }
    for (const points of part.lines ?? []) paths.push(...stretches(spline(points, 6).map((p) => { const u = dot(p, right), v = dot(p, up); return [u, v, depth[cell(u, v)]]; }), ([u, v]) => which[cell(u, v)] === i, false));
    return { name: part.name, paths };
  });
}

/** The lines along which a mask, `nu` by `nv`, is a half: each closed, in steps of the grid. */
function around(mask, nu, nv) {
  const next = new Map(), place = new Map(), id = (a, b, down) => 2 * (b * nu + a) + (down ? 1 : 0);
  for (let b = 0; b + 1 < nv; b++) for (let a = 0; a + 1 < nu; a++) {
    const ring = [[a, b], [a + 1, b], [a + 1, b + 1], [a, b + 1]], v = ring.map(([x, y]) => mask[y * nu + x] - 0.5), out = [], into = [];
    for (let k = 0; k < 4; k++) {
      const m = (k + 1) % 4; if (v[k] > 0 === v[m] > 0) continue;
      const p = ring[k], q = ring[m], t = v[k] / (v[k] - v[m]), key = id(min(p[0], q[0]), min(p[1], q[1]), p[0] === q[0]); place.set(key, [mix(p[0], q[0], t), mix(p[1], q[1], t)]); (v[k] > 0 ? out : into).push(key);
    }
    out.forEach((key, k) => next.set(key, into[k]));
  }
  const loops = [];
  while (next.size) { const loop = []; for (let key = next.keys().next().value; next.has(key); ) { loop.push(place.get(key)); const to = next.get(key); next.delete(key); key = to; } if (loop.length > 24) loops.push(loop); }
  return loops;
}
/** A closed line drawn smooth: each point goes to the middle of its neighbours, a few times. */
function even(line, times) {
  for (let k = 0; k < times; k++) line = line.map((p, i) => { const a = line[(i || line.length) - 1], b = line[(i + 1) % line.length]; return p.map((v, c) => 0.5 * v + 0.25 * (a[c] + b[c])); });
  return line;
}
/** A line with no more points than show: one is left out where the line without it runs within a quarter of a millimetre. */
function thin(points, off = 0.22) {
  if (points.length < 3) return points;
  const a = points[0], b = points.at(-1), run = b.map((v, k) => v - a[k]), long = hypot(...run); let far = -1, where = 0;
  points.forEach((p, i) => { const q = p.map((v, k) => v - a[k]), t = long < 1e-6 ? 0 : max(0, min(1, dot(q, run) / long ** 2)), e = hypot(...q.map((v, k) => v - t * run[k])); if (e > far) (far = e), (where = i); });
  return far <= off ? [a, b] : [...thin(points.slice(0, where + 1), off).slice(0, -1), ...thin(points.slice(where), off)];
}

/**
 * The outline's parts of the heart, set in the body by `place` as heart() is, as they are seen from `stop` ({ azimuth, polar }); in micrometres.
 * The last part is the loft the heart is clicked by: as long, as broad and as deep as its chambers, and of no strength, so that no line of it shows.
 */
export function plate({ at, x, y, z }, { azimuth: a, polar: p }, solid) {
  const eye = [sin(p) * sin(a), cos(p), sin(p) * cos(a)], put = (v) => [0, 1, 2].map((k) => round(10 * (at[k] + v[0] * x[k] + v[1] * y[k] + v[2] * z[k])) * 100);
  const lines = edges([x, y, z].map((way) => dot(way, eye))).map(({ name, paths }) => ({ name, group: "heart", kind: "lines", paths: paths.map(({ points, closed }) => ({ points: points.map(put), ...(closed ? { closed } : {}) })), strength: 0.75, alone: 0.95 }));
  // Its reach at each place along the body, from its foot to its head.
  const back = (q) => { const v = q.map((c, k) => c - at[k]); return [dot(v, x), dot(v, y), dot(v, z)]; }, reach = [];
  const inside = (q) => solid.at(...back(q)) < 0; let low = [1e9, 1e9, 1e9], high = [-1e9, -1e9, -1e9];
  const R = 90, S = 2; for (let i = -R; i <= R; i += S) for (let j = -R; j <= R; j += S) for (let k = -R; k <= R; k += S) { const q = [at[0] + i, at[1] + j, at[2] + k]; if (!inside(q)) continue; low = low.map((v, c) => min(v, q[c])); high = high.map((v, c) => max(v, q[c])); (reach[(i + R) / S] ??= []).push(q); }
  const rows = Object.values(reach).filter((r) => r.length > 6).map((r) => { const e = [0, 1, 2].map((c) => [min(...r.map((q) => q[c])), max(...r.map((q) => q[c]))]); return [e[0][0], (e[1][0] + e[1][1]) / 2, (e[2][0] + e[2][1]) / 2, (e[2][1] - e[2][0]) / 2, (e[1][1] - e[1][0]) / 2]; }), picked = rows.filter((_, i) => i % 5 === 0 || i === rows.length - 1);
  return [...lines, { name: "the heart's reach", group: "heart", kind: "loft", stations: picked.map((row) => [...row.map((v) => round(10 * v) * 100), 0, 0, 1]), strength: 0, alone: 0, edge: 0, pick: 14 }];
}
