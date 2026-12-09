// What the view charts of a comparison (docs/spatial_replay_v2/COMPARISONS.md, "How the view would draw it"), with no
// page under it: what the card draws and what a test holds, from one piece of code.
//
//   sampleAt(run, track, time, side)   a track's value at a time by the reader's own rule (run.sample), its resources
//                                      read first without a seek of the run's own, so that the picture's are not cut
//   sampleNow(...)                     the same where its resources are read already, else { status: "loading", needs }
//   differenceOf({ a, b, series })     the later case less the control, on the playhead's clock: a point where both runs
//                                      saved a sample at one time, and, where only one did, a point blended with the
//                                      other's value by its own track's policy there, marked so. Worked out by the
//                                      viewer, never recorded, and said so; refused across units or kinds.
//   differenceScene(diff, layout)      its marks on a chart: a filled mark at each point, a ring at a blended one, a
//                                      line at nought; nothing is joined, since nothing lies between two points
//   sweepModel(...)                    a sweep's points: each case at its parameters, each run of it a mark, a refused
//                                      pick at its place with its reason, at most LIMITS.charted runs at a time
//   sweepPlace(model, values, layout)  where each mark stands for the values at the playhead (one parameter: across,
//                                      the parameter; up, the value. Two: a grid, each mark coloured by the value)
//   sweepScene(model, values, layout)  the whole chart as a scene (scene.js), for a file or a test
//
// Nothing here makes up a value. A difference is a difference of the runs' own values: saved, or each track's own
// policy's where the other run saved a sample. A mean, a band or a spread of repeats is never worked out: each repeat
// is a mark, or a line, of its own.

import { number } from "../lenses/spatial_words.js";
import { GUTTER, PAD, niceTicks } from "./kinds.js";
import { dots, line, path, rect, text, view, wrap } from "./scene.js";

/** The limits COMPARISONS.md gives ("What the reader keeps, and what it fetches"; provisional): runs on one chart, arms in space. */
export const LIMITS = Object.freeze({ charted: 32, inSpace: 2 });
const SMALL = 10.5;

/** The value of a track at a time, its resources read first (`run.touch`, then the store's reads: no seek of the run's own). */
export async function sampleAt(run, trackId, time, side = "at", options = {}) {
  for (let round = 0; round < 4; round += 1) {
    const needs = new Set(), keep = new Set();
    run.touch(trackId, time, side, needs, keep);
    if (!needs.size) break;
    await Promise.all([...needs].map((name) => run.store.read(name)));
  }
  return run.sample(trackId, time, side, options);
}

/** The same where what it needs is read already; else { status: "loading", needs } with the resources to read. */
export function sampleNow(run, trackId, time, side = "at", options = {}) {
  const needs = new Set(), keep = new Set();
  run.touch(trackId, time, side, needs, keep);
  return needs.size ? { status: "loading", needs } : run.sample(trackId, time, side, options);
}

/** Whether a value read has a number: saved, or given by its track's own policy between samples. */
const hasValue = (found) => found && found.value !== undefined && ["saved", "held", "interpolated"].includes(found.status);

/**
 * Why two tracks cannot be differenced, in words, or null: a difference is of one number of one part, of one kind,
 * and of one unit, word for word (COMPARISONS.md: "never across units"). Never of a category.
 */
export function differenceRefusal(trackA, trackB) {
  if (!trackA || !trackB) return "One of the two runs does not record it.";
  const one = (track) => !track.onPoints && !track.members && (track.axis ?? "entity") === "entity" && track.layout?.value === 1 && Object.keys(track.layout).length === 1;
  if (!one(trackA) || !one(trackB)) return "A difference is worked out of one number of one part only.";
  if (trackA.categories || trackB.categories) return "A category is a word, not a number: no difference is worked out of it.";
  if (trackA.kind !== trackB.kind) return `The two are of different kinds (${trackA.kind} and ${trackB.kind}): no difference is worked out.`;
  if ((trackA.unit ?? "1") !== (trackB.unit ?? "1")) return `The two are of different units (${trackA.unit} and ${trackB.unit}): no difference is worked out across units.`;
  return null;
}

/**
 * The difference of two runs' tracks that correspond, `b` less `a`, worked out by the viewer: { t, v, blended, n,
 * plain, mixed, refused, unit }. `a` and `b` are { run, trackId, entity, shift }: `shift` puts the run's own time on the
 * playhead's clock (a fixed offset, src/spatial/lineup.js; 0 at equal time). `t` is on the playhead's clock.
 *
 *   - Where both runs saved a sample at one time (compared exactly, after the shift), the point is the difference of
 *     the two saved values. Where a time is saved twice in both (a left limit and the sample after it), each is
 *     matched to each; where twice in one only, its later row (src/spatial/series.js: matchesOf, the same rule).
 *   - Where only one run saved a sample at a time, the other run's value there by its own track's policy (the reader's
 *     own `sample`, at its own time, on the side of that sample) makes a point, marked blended (`blended[k]` 1).
 *     Where that policy gives no value (a gap, a masked sample, a track kept at its saved samples only, no state of a
 *     partial run), there is no point.
 *   - A masked sample is no sample. Nothing is joined, smoothed or stretched.
 */
export async function differenceOf({ a, b, series }) {
  const trackA = a.run.tracks.get(a.trackId), trackB = b.run.tracks.get(b.trackId);
  const refused = differenceRefusal(trackA, trackB);
  const empty = (why) => ({ t: new Float64Array(0), v: new Float64Array(0), blended: new Uint8Array(0), n: 0, plain: 0, mixed: 0, refused: why, unit: trackA?.unit ?? null });
  if (refused) return empty(refused);
  const [sa, sb] = await Promise.all([series.read(a.run, a.trackId, a.entity ?? 0), series.read(b.run, b.trackId, b.entity ?? 0)]);
  if (sa.note || sb.note) return empty(sa.note || sb.note);
  const good = (s, row) => !s.ok || s.ok[row] === 1;
  // Whether a row is a segment's left-limit sample: the state just before its time, read on that side.
  const sideOf = (s, row) => {
    for (let g = 0; g + 1 < s.segs.length; g += 1) if (row === s.segs[g + 1] - 1 && s.limits[g]) return "before";
    return "at";
  };
  const shiftA = a.shift ?? 0, shiftB = b.shift ?? 0;
  const out = [];
  let i = 0, j = 0;
  while (i < sa.n || j < sb.n) {
    const ta = i < sa.n ? sa.t[i] + shiftA : Infinity, tb = j < sb.n ? sb.t[j] + shiftB : Infinity, time = Math.min(ta, tb);
    let iEnd = i, jEnd = j;
    while (iEnd < sa.n && sa.t[iEnd] + shiftA === time) iEnd += 1;
    while (jEnd < sb.n && sb.t[jEnd] + shiftB === time) jEnd += 1;
    const rowsA = [], rowsB = [];
    for (let row = i; row < iEnd; row += 1) if (good(sa, row)) rowsA.push(row);
    for (let row = j; row < jEnd; row += 1) if (good(sb, row)) rowsB.push(row);
    if (rowsA.length && rowsB.length) {
      const pairs = rowsA.length > 1 && rowsB.length > 1 ? [[rowsA[0], rowsB[0]], [rowsA.at(-1), rowsB.at(-1)]] : [[rowsA.at(-1), rowsB.at(-1)]];
      for (const [ra, rb] of pairs) out.push([time, sb.v[rb] - sa.v[ra], 0]);
    } else if (rowsA.length || rowsB.length) {
      // One run saved a sample here; the other's own policy gives its value at its own time, on that sample's side.
      const [mine, other, ofMine, shiftOther, sign] = rowsA.length ? [sa, b, rowsA, shiftB, 1] : [sb, a, rowsB, shiftA, -1];
      for (const row of ofMine) {
        const found = await sampleAt(other.run, other.trackId, time - shiftOther, sideOf(mine, row), { entity: other.entity ?? 0 });
        if (!hasValue(found)) continue;
        out.push([time, sign * (found.value - mine.v[row]), 1]);
      }
    }
    i = iEnd;
    j = jEnd;
  }
  const n = out.length, t = new Float64Array(n), v = new Float64Array(n), blended = new Uint8Array(n);
  out.forEach(([time, value, mixed], k) => ((t[k] = time), (v[k] = value), (blended[k] = mixed)));
  const mixed = blended.reduce((sum, flag) => sum + flag, 0);
  return { t, v, blended, n, plain: n - mixed, mixed, refused: null, unit: trackA.unit ?? "1" };
}

/**
 * A difference drawn on a plot `width` by `height` over the stretch [from, to] of the playhead's clock: { items, low,
 * high }, the items in the plot's own pixels. A filled mark at each point, a ring at each blended one, in `tone`; a
 * line at nought where nought lies in its range. Nothing is joined: no value of a difference lies between its points.
 */
export function differenceScene(diff, { width, height, from, to, tone, surface, ink, inset = 5 }) {
  const items = [];
  let low = Infinity, high = -Infinity;
  for (let k = 0; k < diff.n; k += 1) (low = Math.min(low, diff.v[k])), (high = Math.max(high, diff.v[k]));
  if (!diff.n) return { items, low: null, high: null };
  const span = Math.min(low, 0) === Math.max(high, 0) ? 1 : Math.max(high, 0) - Math.min(low, 0), bottom = Math.min(low, 0);
  const x = (time) => ((time - from) * width) / (to - from || 1), y = (value) => height - inset - ((value - bottom) * (height - 2 * inset)) / span;
  items.push(line(0, y(0), width, y(0), ink, { opacity: 0.35, cls: "ch-zero" }));
  const filled = [], rings = [];
  for (let k = 0; k < diff.n; k += 1) (diff.blended[k] ? rings : filled).push(x(diff.t[k]), y(diff.v[k]));
  if (filled.length) items.push(dots(filled, tone, { r: 2.2, cls: "ch-difference" }));
  if (rings.length) items.push(dots(rings, tone, { r: 2.6, cls: "ch-difference ch-blended" }), dots(rings, surface, { r: 1.3, cls: "ch-blended-hole" }));
  return { items, low: Math.min(low, 0), high: Math.max(high, 0) };
}

/**
 * A sweep's points: { parameters, points, charted, total, from, cases }. `comparison` is the manifest's sweep; `manifest`
 * gives the parameters' labels and units; `cases` is casesOf (src/spatial/comparisons.js); `refusals` the refused picks
 * read ({ run_id, reason } or { run_id, unread }). Each case is a point at the numbers its first run, or its refused
 * pick, gives each parameter (as both validators read it): each of its runs is a mark, in the manifest's order, and a
 * refused pick keeps its place with its reason. `from` is the first run charted: at most LIMITS.charted runs are
 * charted at a time, in the order of the cases, and `charted` and `total` say how many.
 */
export function sweepModel({ comparison, manifest, cases, refusals = [], from = 0 }) {
  const ids = Array.isArray(comparison?.parameter_ids) ? comparison.parameter_ids : [];
  const declared = Array.isArray(manifest?.parameters) ? manifest.parameters : [];
  const parameters = ids.map((id) => declared.find((item) => item?.parameter_id === id) ?? { parameter_id: id, label: id, unit: "1" });
  const points = [];
  let k = 0;
  for (const caseId of Array.isArray(comparison?.cases) ? comparison.cases : []) {
    const found = cases.get(caseId);
    if (!found) continue;
    const given = (found.runs[0] ?? found.picks[0])?.parameters ?? {};
    const at = ids.map((id) => given[id]);
    for (const run of found.runs) points.push({ case_id: caseId, run_id: run.run_id, label: run.label, replicate: run.replicate ?? null, at, place: k++, refused: null });
    // A refused pick keeps its place, with its reason: it is no run, and nothing of it is a value.
    for (const pick of found.picks) {
      const said = refusals.find((item) => item.run_id === pick.run_id);
      points.push({ case_id: caseId, run_id: pick.run_id, label: pick.run_id, replicate: pick.replicate ?? null, at, place: null, refused: said?.reason ?? (said?.unread ? `its record cannot be read: ${said.unread}` : "a check refused it before it ran") });
    }
  }
  const total = k, start = Math.max(0, Math.min(from, Math.max(0, total - 1)));
  for (const point of points) point.charted = point.place === null || (point.place >= start && point.place < start + LIMITS.charted);
  return { parameters, points, total, from: start, charted: Math.min(LIMITS.charted, total - start), two: parameters.length === 2 };
}

/** A tone of the grid's ramp for a value from 0 to 1, light to deep in the light theme and the other way in the dark: the viewer's own choice. */
export function rampOf(u, dark) {
  const a = dark ? [0x1d, 0x34, 0x4c] : [0xe3, 0xee, 0xf9], b = dark ? [0x9f, 0xd0, 0xff] : [0x0b, 0x3d, 0x91];
  const c = a.map((value, n) => Math.round(value + (b[n] - value) * Math.min(1, Math.max(0, u))));
  return `#${c.map((value) => value.toString(16).padStart(2, "0")).join("")}`;
}

/**
 * Where each mark of a sweep stands for the values at the playhead: [{ point, x, y, fill, kind, value, why }] for each
 * point charted, in the plot's own pixels. `values` maps a run's id to what it gives at the playhead: { value } or
 * { why } (no state then, or still being read). With one parameter: across, the parameter; up, the value on the scale
 * [low, high] (the saved samples' range over the runs charted); repeats at one place stand at one x. With two: across
 * and up the two parameters, and each mark's fill the value on the viewer's ramp. A refused pick stands at its place
 * with no value (`kind` "refused"); a run with none at this time likewise (`kind` "none").
 */
export function sweepPlace(model, values, { width, height, low, high, tones = () => null, dark = false, inset = 8 }) {
  const across = model.points.filter((point) => point.charted).map((point) => point.at[0]).filter((value) => typeof value === "number");
  const up = model.two ? model.points.filter((point) => point.charted).map((point) => point.at[1]).filter((value) => typeof value === "number") : [];
  const span = (list) => ({ low: Math.min(...list), high: Math.max(...list) });
  const ax = span(across), ay = model.two ? span(up) : { low, high };
  const scale = (value, range, size, flip) => {
    const u = range.high > range.low ? (value - range.low) / (range.high - range.low) : 0.5;
    return flip ? size - inset - u * (size - 2 * inset) : inset + u * (size - 2 * inset);
  };
  const out = [];
  // Repeats at one point stand at one place: in a grid, side by side about it, so that each is seen.
  const byPlace = new Map();
  for (const point of model.points) {
    if (!point.charted) continue;
    const key = point.at.join("\n");
    byPlace.set(key, [...(byPlace.get(key) ?? []), point]);
  }
  for (const point of model.points) {
    if (!point.charted) continue;
    const x = scale(point.at[0], ax, width, false);
    const found = point.refused ? null : values.get(point.run_id);
    const value = found && typeof found.value === "number" ? found.value : null;
    const kind = point.refused ? "refused" : value === null ? "none" : "value";
    if (!model.two) {
      const y = kind === "value" ? scale(value, ay, height, true) : height - 6; // with no value: on the foot of the plot, at its own place
      out.push({ point, x, y, fill: tones(point) ?? null, kind, value, why: point.refused ?? found?.why ?? null });
    } else {
      const siblings = byPlace.get(point.at.join("\n")), n = siblings.indexOf(point), shift = (n - (siblings.length - 1) / 2) * 7;
      const u = kind === "value" && high > low ? (value - low) / (high - low) : 0.5;
      out.push({ point, x: x + shift, y: scale(point.at[1], ay, height, true), fill: kind === "value" ? rampOf(u, dark) : null, kind, value, why: point.refused ?? found?.why ?? null });
    }
  }
  return { marks: out, across: ax, up: ay };
}

/**
 * A sweep's chart as a scene (scene.js): its axes with the parameters' names and units, each mark where `sweepPlace`
 * puts it (a filled mark for a value, a ring for a run with none at this time, a cross for a refused pick), and its
 * notes. `quantity` is { label, unit }; `time` the playhead's, for the head.
 */
export function sweepScene(model, values, { width = 420, plotHeight = 140, theme, low, high, quantity, time, tones = () => null, dark = false, notes = [] }) {
  const w = width - GUTTER - PAD, h = plotHeight, items = [];
  let y = 0;
  const head = `${quantity.label}${quantity.unit && quantity.unit !== "1" ? ` (${quantity.unit})` : ""} against ${model.parameters.map((item) => `${item.label}${item.unit && item.unit !== "1" ? ` (${item.unit})` : ""}`).join(" and ")}, at ${number(time)} s`;
  for (const words of wrap(head, width - 8, 12)) (y += 15), items.push(text(4, y - 3, words, theme.ink, { size: 12, weight: 600, cls: "ch-sweep-title" }));
  y += 7;
  const placed = sweepPlace(model, values, { width: w, height: h, low, high, tones: (point) => tones(point), dark });
  const marks = [];
  // The across axis: the parameter's own values, each a step.
  for (const tick of niceTicks(placed.across.low, placed.across.high, Math.max(2, Math.floor(w / 80)))) {
    const at = placed.across.high > placed.across.low ? 8 + ((tick - placed.across.low) * (w - 16)) / (placed.across.high - placed.across.low) : w / 2;
    marks.push(line(at, 0, at, h, theme.line, { cls: "ch-grid" }));
    items.push(text(GUTTER + at, y + h + 13, number(tick), theme.muted, { size: SMALL, anchor: "middle", cls: "ch-tick" }));
  }
  const upRange = placed.up;
  if (Number.isFinite(upRange.low)) for (const tick of upRange.high > upRange.low ? niceTicks(upRange.low, upRange.high, 3) : [upRange.low]) {
    const at = upRange.high > upRange.low ? h - 8 - ((tick - upRange.low) * (h - 16)) / (upRange.high - upRange.low) : h / 2;
    marks.push(line(0, at, w, at, theme.line, { cls: "ch-grid" }));
    items.push(text(GUTTER - 6, y + at + 3.5, number(tick), theme.muted, { size: SMALL, anchor: "end", cls: "ch-tick" }));
  }
  for (const mark of placed.marks) {
    const tone = mark.fill ?? theme.ink;
    if (mark.kind === "refused") marks.push(path([[mark.x - 4, mark.y - 4, mark.x + 4, mark.y + 4], [mark.x - 4, mark.y + 4, mark.x + 4, mark.y - 4]], theme.ink, { width: 1.6, cls: "ch-sweep-refused" }));
    else if (mark.kind === "none") marks.push(dots([mark.x, mark.y], tone, { r: 3.4, cls: "ch-sweep-none" }), dots([mark.x, mark.y], theme.surface, { r: 2, cls: "ch-sweep-none-hole" }));
    else marks.push(dots([mark.x, mark.y], model.two ? theme.ink : tone, { r: model.two ? 4.6 : 3.2, cls: "ch-sweep-mark" }), ...(model.two ? [dots([mark.x, mark.y], tone, { r: 3.6, cls: "ch-sweep-fill" })] : []));
  }
  items.push(view(GUTTER, y, w, h, marks, { cls: "ch-plot ch-sweep" }));
  items.push(text(GUTTER + w / 2, y + h + 27, `${model.parameters[0].label}${model.parameters[0].unit && model.parameters[0].unit !== "1" ? ` (${model.parameters[0].unit})` : ""}`, theme.muted, { size: SMALL, anchor: "middle", cls: "ch-axis-name" }));
  y += h + 32;
  for (const note of notes) for (const words of wrap(note, width - 8, SMALL)) (y += 14), items.push(text(4, y - 3, words, theme.muted, { size: SMALL, cls: "ch-chart-note" }));
  return { scene: { width, height: y + 6, items: [rect(0, 0, width, y + 6, theme.surface, { cls: "ch-surface" }), ...items] }, placed };
}
