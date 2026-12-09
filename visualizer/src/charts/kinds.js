// The kinds of chart, each drawn into a scene (scene.js) from series read whole (src/spatial/series.js), with no page
// under it.
//
//   Chart        what every kind shares: its head (what is charted, its unit, the range of its saved samples), the
//                frame of a plot on the sheet's time axis with the run's events, and its notes, which say what the
//                chart did that a reader cannot see (least and greatest in a column, a rate worked out, a run that
//                did not save it)
//   LineChart    numbers over time, on one axis: a held value as steps, a value its policy joins as its saved samples
//                joined, and a value kept at its saved samples only as a mark at each sample, with nothing between
//   StripChart   categories over time: each a strip of its states, under the package's own names
//   RowsChart    several quantities as rows under one another, each row on its own scale: a number as a small line,
//                a category as a strip
//   PairChart    one quantity against another, at the times both were saved
//
//   KINDS        the table of them, by the name each has in the address (request.js). A new kind is a class here and
//                its entry there: it gives `refuses` (why rows cannot be drawn as it) and `body` (its marks).
//
// A chart draws saved samples as saved. Two quantities share an axis only where they are of one unit. A scale is the
// range of the saved samples of everything on the axis, over the whole of the runs shown, or the user's own.
//
// What a chart is asked to draw (its spec), which the sheet makes of a chart asked for (sheet.js: specOf):
//   { kind, label, rows, asked, scale }  label: a heading or null; scale: null (the data's range) or [low, high] (the
//                              user's); asked: how many series the chart asks for, which its rows need not number
//   a row                      { of, name, label, unit, categories, said, lacking, parts }: one quantity of one part;
//                              `of` is the place of the series asked for that it is a row of; `name` is the
//                              quantity's own and `label` the same with its part where the track has several; `said`
//                              is what the viewer worked out and how, in words; `lacking` the runs that did not save
//                              it, or that it is not worked out in
//   a part                     { arm, series, shift, extent }: the row in one run shown, and how far its own times are
//                              moved onto the sheet's (runs lined up at an event)
// And what the sheet gives each chart (its env):
//   { width, theme, from, to, ticks, arms, events, intervals, plotHeight }

import { number } from "../lenses/spatial_words.js";
import { matchesOf, strip, trace } from "../spatial/series.js";
import { DASHES, dots, fit, lightFill, line, path, rect, text, view, widthOf, wrap } from "./scene.js";

export const GUTTER = 56; // the room at the left of a plot for its scale's numbers
export const PAD = 10; // the room at its right
const HEAD = 15, NOTE = 14, SMALL = 10.5;
/** How wide each run's line is drawn: the first wider and under, the second finer and over it, so that where the two run together both are seen. */
export const ARM_WIDTHS = Object.freeze([2.6, 1.4]);

/** Round steps across a range: at most `most` + 1 of them, at 1, 2 or 5 times a power of ten. */
export function niceTicks(low, high, most = 4) {
  if (!(high > low)) return Number.isFinite(low) ? [low] : [];
  const span = high - low, power = 10 ** Math.floor(Math.log10(span / most));
  const step = [1, 2, 5, 10].map((times) => times * power).find((size) => span / size <= most);
  const ticks = [];
  for (let k = Math.ceil(low / step - 1e-9); k * step <= high + step * 1e-9; k += 1) ticks.push(k * step === 0 ? 0 : k * step);
  return ticks;
}

const unitOf = (unit) => (unit && unit !== "1" ? ` ${unit}` : "");
/** Whether a row is kept at its saved samples only in a run shown, and so drawn there as marks (a row made by hand may have no parts). */
const sampledRow = (row) => Boolean(row.parts?.some((part) => part.series?.sampleOnly));
const rangeWords = (low, high, unit) => (low === high ? `${number(low)}${unitOf(unit)}` : `${number(low)} to ${number(high)}${unitOf(unit)}`);
/** The least and the greatest of the saved samples of some parts: { low, high, count }. */
function extentOver(parts) {
  const counted = parts.filter((part) => part.extent.count > 0);
  return { low: Math.min(...counted.map((part) => part.extent.low)), high: Math.max(...counted.map((part) => part.extent.high)), count: counted.reduce((sum, part) => sum + part.extent.count, 0) };
}

export class Chart {
  /** Its name in the address, and on the page. */
  static id = "";
  static label = "";
  /** Whether its plot lies on the sheet's time axis (a cursor at the playhead, a press that seeks to a time). */
  static timed = true;

  /**
   * Why these rows cannot be drawn as this kind, in words; null where they can. `arms` is how many runs are shown,
   * and `asked` how many series the chart asks for (its spec's): a series may be several rows, or none.
   */
  static refuses() {
    return null;
  }

  constructor(spec) {
    this.spec = spec;
  }

  /** What stands at the chart's head: what is charted, and the range of its saved samples. */
  title() {
    return this.names();
  }

  /** What is charted, by name: each quantity once, with how many parts it is charted of where there are several. */
  names() {
    const found = new Map();
    for (const row of this.spec.rows) found.set(row.name ?? row.label, [...(found.get(row.name ?? row.label) ?? []), row]);
    return [...found].map(([name, rows]) => (rows.length > 1 ? `${name} (${rows.length} parts)` : rows[0].label)).join(", ");
  }

  /**
   * The chart drawn: { kind, height, items, plot, from, to, notes, says, ... }. `plot` is the box of its plot on the
   * time axis ({ x, y, w, h }), or null for a kind that has none; `says` is the chart in words.
   */
  build(env) {
    const { theme, width } = env, items = [], notes = [];
    let y = 0;
    const refused = this.constructor.refuses(this.spec.rows, env.arms.length, this.spec.asked) ||(this.spec.rows.every((row) => row.parts.every((part) => !part.extent.count)) ? this.nothing() : null);
    // A heading given to the chart (by a package's hint or an address) stands first. It is never a quantity's name:
    // what is charted follows under it in the quantities' own names, as on a chart with no heading.
    for (const words of this.spec.label ? wrap(this.spec.label, width - 8, 12) : []) {
      y += HEAD;
      items.push(text(4, y - 3, words, theme.ink, { size: 12, weight: 600, cls: "ch-chart-label" }));
    }
    for (const [k, words] of wrap(this.title(), width - 8, 12).entries()) {
      y += HEAD;
      items.push(text(4, y - 3, words, this.spec.label ? theme.muted : theme.ink, { size: this.spec.label ? 11 : 12, weight: this.spec.label ? 400 : 600, cls: k ? null : "ch-chart-title" }));
    }
    const made = refused ? { y, plot: null, notes: [refused] } : this.body(items, env, y + 7, notes);
    y = made.y;
    for (const row of this.spec.rows) {
      if (row.said) notes.push(row.said);
      for (const lack of row.lacking ?? []) notes.push(lack);
    }
    const all = [...(made.notes ?? []), ...notes];
    if (made.plot && all.length) y += 4; // a little air between a plot's lowest number and the first note under it
    for (const note of all) {
      for (const words of wrap(note, width - 8, SMALL)) {
        y += NOTE;
        items.push(text(4, y - 3, words, theme.muted, { size: SMALL, cls: "ch-chart-note" }));
      }
    }
    return { ...made, kind: this.constructor.id, timed: this.constructor.timed && Boolean(made.plot), height: y + 6, items, from: env.from, to: env.to, notes: all, refused: refused ?? null, title: this.spec.label || this.title(), says: `${this.spec.label ? `${this.spec.label}: ` : ""}${this.title()}. ${all.join(" ")}`.trim() };
  }

  /** What is said where no run shown has a saved sample of anything asked for. */
  nothing() {
    const notes = this.spec.rows.flatMap((row) => row.parts.map((part) => part.series.note)).filter(Boolean);
    return notes.length ? `Nothing is drawn: ${[...new Set(notes)].join(" ")}` : "Nothing is drawn: no run shown has a saved sample of it.";
  }

  /** The frame of a plot on the time axis: its hairlines at the sheet's steps of time, the run's events, and the stretches of events known only within an interval. */
  frame(env, height) {
    const { theme, from, to } = env, w = env.width - GUTTER - PAD, x = (time) => ((time - from) * w) / (to - from);
    const marks = [];
    for (const tick of env.ticks) marks.push(line(x(tick), 0, x(tick), height, theme.line, { cls: "ch-grid" }));
    // An event known only within an interval is drawn as the stretch it lies in, never as a point.
    for (const span of env.intervals) marks.push(rect(x(span.earliest), 0, Math.max(1, x(span.latest) - x(span.earliest)), height, theme.ink, { opacity: 0.1, cls: "ch-interval" }));
    for (const event of env.events) marks.push(line(x(event.time), 0, x(event.time), height, theme.ink, { opacity: 0.5, cls: "ch-event" }));
    return marks;
  }

  /** A scale's numbers and hairlines for a plot `height` tall from `top`: returns { yAt, yPer } with y = yAt + yPer * value inside the plot. With `ends`, its numbers are its least and its greatest, and no round steps between. */
  axis(items, env, top, height, low, high, { most = 3, inset = 5, ends = false } = {}) {
    const { theme } = env, flat = !(high > low), yPer = flat ? 0 : -(height - 2 * inset) / (high - low), yAt = flat ? height / 2 : height - inset - yPer * low;
    const marks = [];
    for (const tick of flat ? [low] : ends ? [low, high] : niceTicks(low, high, most)) {
      const y = yAt + yPer * tick;
      marks.push(line(0, y, env.width - GUTTER - PAD, y, theme.line, { cls: "ch-grid" }));
      items.push(text(GUTTER - 6, top + y + 3.5, number(tick), theme.muted, { size: SMALL, anchor: "end", cls: "ch-tick" }));
    }
    return { yAt, yPer, marks };
  }

  /**
   * A row's traces, one for each run that saved it: the marks, and what was drawn of each ({ dense, sampled, samples,
   * columns }, with the row's `label` and the run's `arm`). A series kept at its saved samples only (the trace's
   * `sampled`) is drawn as its samples and never as a line: a dot at each, or where the samples outnumber the columns
   * a column's upright mark. A mark carries no dash.
   */
  traces(env, row, { yAt, yPer, colour, dash = null }) {
    const marks = [], drawn = [], width = env.width - GUTTER - PAD;
    for (const part of row.parts) {
      const found = trace(part.series, { from: env.from, to: env.to, width, shift: part.shift, yAt, yPer });
      const stroke = colour(part.arm);
      if (found.sampled) {
        // A column's dot, where the samples outnumber the columns, is as wide as a column's upright mark.
        const r = found.dense ? (ARM_WIDTHS[part.arm] ?? 2) / 2 : markRadius(part.arm, width, found.samples);
        // Whether the marks stand less than a pixel apart, and so run together to the eye: the chart then says so.
        found.close = !found.dense && found.samples > 0 && width / found.samples - 2 * r < 1 - 1e-9;
        if (found.lines.length) marks.push(path(found.lines, stroke, { width: ARM_WIDTHS[part.arm] ?? 2, cls: `ch-marks ch-sampled ch-arm-${part.arm}` }));
        if (found.dots.length) marks.push(dots(found.dots, stroke, { r, cls: `ch-dots ch-sampled ch-arm-${part.arm}` }));
      } else {
        marks.push(path(found.lines, stroke, { dash, width: ARM_WIDTHS[part.arm] ?? 2, cls: `ch-line ch-arm-${part.arm}` }));
        if (found.dots.length) marks.push(dots(found.dots, stroke, { cls: `ch-dots ch-arm-${part.arm}` }));
      }
      drawn.push(Object.assign(found, { label: row.label, arm: part.arm }));
    }
    return { marks, drawn };
  }

  /** What a chart says where samples outnumbered its pixel columns, of the traces it drew as lines. */
  denseNote(drawn) {
    const dense = drawn.filter((found) => found.dense && !found.sampled);
    if (!dense.length) return null;
    const most = Math.max(...dense.map((found) => found.samples));
    return `More saved samples than pixel columns (up to ${most.toLocaleString("en-US")} in ${dense[0].columns.toLocaleString("en-US")}): each column draws the least and the greatest saved value in it, so no extreme is lost.`;
  }

  /**
   * What a chart says of the traces it drew as marks: which quantity is kept at its saved samples only (and in which
   * run, where two are shown), that each saved sample is a mark with nothing between, and what the picture cannot
   * show of that: that the marks run together where they stand less than a pixel apart, and, where the samples
   * outnumbered the pixel columns, what a column then shows.
   */
  sampledNote(drawn, env) {
    const kept = drawn.filter((found) => found.sampled && found.samples > 0);
    if (!kept.length) return null;
    const names = [...new Set(kept.map((found) => `${found.label}${env.arms.length > 1 ? ` (${env.arms[found.arm].label})` : ""}${found.partly ? ", in part of the run and drawn so throughout," : ""}`))], many = names.length > 1;
    const dense = kept.filter((found) => found.dense), most = Math.max(0, ...dense.map((found) => found.samples));
    const close = kept.filter((found) => found.close), closest = Math.max(0, ...close.map((found) => found.samples));
    return `${names.join("; ")} ${many ? "are" : "is"} kept at ${many ? "their" : "its"} saved samples only: each saved sample is drawn as a mark at its time, and nothing is drawn between two of them.${close.length ? ` The marks stand less than a pixel apart here (up to ${closest.toLocaleString("en-US")} across ${close[0].columns.toLocaleString("en-US")} pixels) and run together to the eye: a shorter stretch of time shows each of them.` : ""}${dense.length ? ` More saved samples than pixel columns (up to ${most.toLocaleString("en-US")} in ${dense[0].columns.toLocaleString("en-US")}): each column that holds samples draws one upright mark from the least to the greatest saved value in it, so no extreme is lost, and no column is joined to the next.` : ""}`;
  }
}

/**
 * How large a mark of a saved sample is drawn (its radius): the first run's the larger, under the second's, so that
 * where two runs' samples are at one place both are seen; and smaller where the samples stand close (`samples` of
 * them across `width` pixels), a pixel left between two while the picture has the room. It is never finer than the
 * run's own line (ARM_WIDTHS), so that it stays legible: where the room is less than that, the marks touch, and the
 * chart says that they run together.
 */
export const MARK_RADII = Object.freeze([2.2, 1.4]);
export const markRadius = (arm, width, samples) => Math.max((ARM_WIDTHS[arm] ?? 2) / 2, Math.min(MARK_RADII[arm] ?? 1.5, (width / Math.max(1, samples) - 1) / 2));

/** Numbers over time on one axis. */
export class LineChart extends Chart {
  static id = "line";
  static label = "Line";

  static refuses(rows, arms = 1) {
    if (rows.some((row) => row.categories)) return "A category has no scale to lie on: it is drawn as a strip.";
    const units = [...new Set(rows.map((row) => row.unit || "1"))];
    if (units.length > 1) return `Of different units (${units.join(", ")}): they stand in charts of their own under the one time axis, or as rows.`;
    const most = arms > 1 ? DASHES.length : 5;
    // Said where a line is asked for (the chart stands refused in these words, and the command line writes nothing) and
    // where it is offered among the kinds (a choice not open, with why): so they say what to ask for, never that the
    // rows were drawn. Asked for no kind, they are drawn as rows (defaultKind).
    if (rows.length > most) return `${rows.length} quantities on one axis${arms > 1 ? " of two runs" : ""} cannot be told apart: no more than ${most} are overlaid. Chart them as rows, or in charts of their own.`;
    // With two runs the tone is the run's and a quantity is told by its dash. A quantity kept at its saved samples
    // only is drawn as marks, which carry no dash: one such among lines is told by that, two are not.
    const marked = rows.filter(sampledRow).length;
    if (arms > 1 && marked > 1) return `${marked} quantities kept at their saved samples only are drawn as marks, which carry no dash to tell them apart on one axis of two runs. Chart them as rows, or in charts of their own.`;
    return null;
  }

  title() {
    const rows = this.spec.rows, parts = rows.flatMap((row) => row.parts), extent = extentOver(parts), unit = rows[0]?.unit;
    const range = extent.count ? ` · ${rangeWords(extent.low, extent.high, unit)}` : "";
    return `${this.names()}${range}${this.spec.scale ? ` · drawn on a scale set by hand, ${rangeWords(this.spec.scale[0], this.spec.scale[1], unit)}` : ""}`;
  }

  body(items, env, top) {
    const { theme } = env, rows = this.spec.rows, height = env.plotHeight, w = env.width - GUTTER - PAD;
    const extent = extentOver(rows.flatMap((row) => row.parts)), [low, high] = this.spec.scale ?? [extent.low, extent.high];
    const two = env.arms.length > 1, many = rows.length > 1;
    let y = top;
    // Where several quantities share the axis, a key tells them apart: by tone in one run, by dash where tone tells the runs apart.
    if (many) {
      let x = GUTTER;
      y += 14;
      for (const [s, row] of rows.entries()) {
        const words = row.label, wide = 26 + widthOf(words, SMALL) + 12;
        if (x > GUTTER && x + wide > env.width - PAD) (x = GUTTER), (y += 14);
        // The key of a quantity drawn as marks in every run is three marks, not a line.
        const key = sampledRow(row) && row.parts.every((part) => part.series.sampleOnly) ? dots([x + 3, y - 4, x + 10, y - 4, x + 17, y - 4], two ? theme.ink : theme.tones[s], { cls: "ch-key" }) : path([[x, y - 4, x + 20, y - 4]], two ? theme.ink : theme.tones[s], { dash: two ? DASHES[s] : null, cls: "ch-key" });
        items.push(key, text(x + 26, y, words, theme.muted, { size: SMALL, cls: "ch-key-words" }));
        x += wide;
      }
      y += 4;
    }
    const scale = this.axis(items, env, y, height, low, high), marks = [...scale.marks, ...this.frame(env, height)], drawn = [];
    for (const [s, row] of rows.entries()) {
      const made = this.traces(env, row, { ...scale, colour: (arm) => (two ? theme.arms[arm] : many ? theme.tones[s] : theme.arms[0]), dash: two && many ? DASHES[s] : null });
      marks.push(...made.marks);
      drawn.push(...made.drawn);
    }
    items.push(view(GUTTER, y, w, height, marks, { cls: "ch-plot" }));
    return { y: y + height, plot: { x: GUTTER, y, w, h: height }, notes: [this.denseNote(drawn), this.sampledNote(drawn, env)].filter(Boolean), dense: drawn.some((found) => found.dense) };
  }
}

/** The tone of each word of the categories of some rows: one tone a word, in the order the rows name them; past the tones, `other`. */
function tonesOf(rows, theme) {
  const words = [];
  for (const row of rows) for (const word of Object.values(row.categories ?? {})) if (!words.includes(word)) words.push(word);
  return { words, of: (word) => theme.tones[words.indexOf(word)] ?? theme.other };
}

/** What rows of quantities share, whether every row is a category (a strip) or not (rows): a row's name, then its line or its strips. */
class Rows extends Chart {
  body(items, env, top) {
    const { theme } = env, rows = this.spec.rows, w = env.width - GUTTER - PAD, two = env.arms.length > 1;
    const tones = tonesOf(rows, theme), drawn = [], notes = [];
    let y = top, mixed = 0, past = false, first = null, last = top;
    // The words of the categories, each beside its tone.
    if (tones.words.length) {
      let x = GUTTER;
      y += 14;
      for (const word of tones.words) {
        const wide = 16 + widthOf(word, SMALL) + 12;
        if (x > GUTTER && x + wide > env.width - PAD) (x = GUTTER), (y += 14);
        items.push(rect(x, y - 9, 11, 9, tones.of(word), { rx: 2, cls: "ch-key" }), text(x + 16, y, word, theme.muted, { size: SMALL, cls: "ch-key-words" }));
        if (tones.of(word) === theme.other) past = true;
        x += wide;
      }
      y += 6;
    }
    for (const row of rows) {
      if (rows.length > 1 || !row.categories) {
        const extent = row.categories ? null : extentOver(row.parts);
        y += 14;
        items.push(text(GUTTER, y - 3, fit(`${row.label}${extent?.count ? ` · ${rangeWords(extent.low, extent.high, row.unit)}` : ""}`, w, 11), theme.ink, { size: 11, cls: "ch-row-name" }));
      }
      first ??= y;
      if (row.categories) {
        for (const part of row.parts) {
          const found = strip(part.series, { from: env.from, to: env.to, width: w, shift: part.shift }), marks = [...this.frame(env, 14)], BAND = 14;
          const wordOf = (state) => row.categories[String(state)] ?? `Category ${state}`;
          for (let k = 0; k + 2 < found.spans.length; k += 3) {
            const word = wordOf(found.spans[k + 2]), fill = tones.of(word);
            // A 2px gap in the surface's own colour parts two states that touch.
            marks.push(rect(found.spans[k], 1, Math.max(1, found.spans[k + 1] - (found.spans[k + 1] > 4 ? 1.5 : 0)), BAND - 2, fill, { rx: found.spans[k + 1] > 6 ? 2 : 0, cls: "ch-state" }));
            if (widthOf(word, SMALL) + 10 <= found.spans[k + 1]) marks.push(text(found.spans[k] + 5, BAND - 4.5, word, lightFill(fill) ? "#12283a" : "#ffffff", { size: SMALL, cls: "ch-state-word" }));
          }
          for (let k = 0; k + 2 < found.ticks.length; k += 3) marks.push(rect(found.ticks[k], 0, found.ticks[k + 1], BAND, Number.isNaN(found.ticks[k + 2]) ? theme.mixed : tones.of(wordOf(found.ticks[k + 2])), { cls: Number.isNaN(found.ticks[k + 2]) ? "ch-state-mixed" : "ch-state" }));
          mixed += found.mixed;
          // Which run a strip is of: a mark of the run's own tone at its left.
          if (two) items.push(rect(GUTTER - 12, y + 2, 6, BAND - 4, theme.arms[part.arm], { rx: 2, cls: `ch-arm-key ch-arm-${part.arm}` }));
          items.push(view(GUTTER, y, w, BAND, marks, { cls: "ch-plot ch-strip" }));
          y += BAND + 3;
          drawn.push(found);
        }
        y += 3;
      } else {
        const HEIGHT = 44, extent = extentOver(row.parts), scale = this.axis(items, env, y, HEIGHT, extent.low, extent.high, { ends: true, inset: 5 });
        const made = this.traces(env, row, { ...scale, colour: (arm) => theme.arms[arm] });
        items.push(view(GUTTER, y, w, HEIGHT, [...scale.marks, ...this.frame(env, HEIGHT), ...made.marks], { cls: "ch-plot" }));
        drawn.push(...made.drawn);
        y += HEIGHT + 6;
      }
      last = y;
    }
    if (mixed) notes.push(`${mixed.toLocaleString("en-US")} pixel ${mixed === 1 ? "column holds" : "columns hold"} more than one state: ${mixed === 1 ? "it is" : "each is"} drawn in grey, since no one state is the column's.`);
    if (past) notes.push(`More than ${theme.tones.length} states: the ones past the fifth share one grey, each with its word where it fits.`);
    const dense = this.denseNote(drawn.filter((found) => "dense" in found));
    if (dense) notes.push(dense);
    const sampled = this.sampledNote(drawn.filter((found) => "dense" in found), env);
    if (sampled) notes.push(sampled);
    return { y, plot: first === null ? null : { x: GUTTER, y: first, w, h: Math.max(1, last - first - 3) }, notes, dense: Boolean(dense), mixed };
  }
}

/** Categories over time: each a strip of its states. */
export class StripChart extends Rows {
  static id = "strip";
  static label = "Strip of states";

  static refuses(rows) {
    return rows.every((row) => row.categories) ? null : "Not a category: a number is drawn as a line, or as a row.";
  }
}

/** Several quantities as rows under one another, each on its own scale. */
export class RowsChart extends Rows {
  static id = "rows";
  static label = "Rows";
}

/** One quantity against another, at the times both were saved. */
export class PairChart extends Chart {
  static id = "pair";
  static label = "One against another";
  static timed = false;

  /**
   * A pair takes exactly two series, the first across and the second up, and each of the two is one quantity of one
   * part. It is the series asked for that are counted (`asked`), not the rows: a series that names no part is every
   * part of its track, several rows, and one series still. With no count given it refuses: two rows alone are no pair.
   */
  static refuses(rows, arms = 1, asked = null) {
    const spread = rows.some((row, k) => rows.findIndex((other) => other.of === row.of) !== k);
    if (asked !== 2) return `One quantity against another takes exactly two series, the first across and the second up${Number.isInteger(asked) ? `: this chart asks for ${asked}` : ""}.${spread ? " A series that names no part is every part of its track, and is still one series." : ""}`;
    if (spread) return "One quantity against another takes one part of each of its two series: a series that names no part is every part of its track. Name the part (track@part).";
    if (rows.length !== 2) return "One quantity against another needs both of its two series, and one of them cannot be charted here.";
    if (rows.some((row) => row.categories)) return "A category has no scale to lie on: it cannot be one of the two.";
    return null;
  }

  title() {
    const [across, up] = this.spec.rows;
    const named = (row) => `${row.label}${row.unit && row.unit !== "1" ? ` (${row.unit})` : ""}`;
    return PairChart.refuses(this.spec.rows, 1, this.spec.asked) ? super.title() : `${named(up)} against ${named(across)}`;
  }

  body(items, env, top, notes) {
    const { theme } = env, [across, up] = this.spec.rows, w = env.width - GUTTER - PAD, height = Math.round(Math.min(w, env.plotHeight * 1.6));
    const xs = extentOver(across.parts), ys = extentOver(up.parts), [yLow, yHigh] = this.spec.scale ?? [ys.low, ys.high];
    const scale = this.axis(items, env, top, height, yLow, yHigh, { most: 4 });
    const inset = 5, flat = !(xs.high > xs.low), xPer = flat ? 0 : (w - 2 * inset) / (xs.high - xs.low), xAt = flat ? w / 2 : inset - xPer * xs.low;
    const marks = [...scale.marks], found = [];
    for (const tick of flat ? [xs.low] : niceTicks(xs.low, xs.high, Math.max(2, Math.floor(w / 80)))) {
      marks.push(line(xAt + xPer * tick, 0, xAt + xPer * tick, height, theme.line, { cls: "ch-grid" }));
      items.push(text(GUTTER + xAt + xPer * tick, top + height + 13, number(tick), theme.muted, { size: SMALL, anchor: "middle", cls: "ch-tick" }));
    }
    for (const part of across.parts) {
      const other = up.parts.find((item) => item.arm === part.arm);
      if (!other) continue;
      const pairs = matchesOf(part.series, other.series), a = part.series, b = other.series;
      // Where either of the two is kept at its saved samples only, it has no value between two samples, so no pair is
      // joined to the next: each is a mark of its own.
      const apart = Boolean(a.sampleOnly || b.sampleOnly);
      // Only the pairs whose time lies in the stretch of time shown.
      const rows = [];
      for (let k = 0; k < pairs.a.length; k += 1) if (a.t[pairs.a[k]] + part.shift >= env.from && a.t[pairs.a[k]] + part.shift <= env.to) rows.push(k);
      const many = rows.length > 4 * w, points = [], lines = [];
      if (many) {
        // More pairs than the plot has room to join: every pixel that holds a pair is drawn once, and nothing is joined.
        const seen = new Set();
        for (const k of rows) {
          const x = Math.round(xAt + xPer * a.v[pairs.a[k]]), y = Math.round(scale.yAt + scale.yPer * b.v[pairs.b[k]]), key = x * 65536 + y;
          if (seen.has(key)) continue;
          seen.add(key);
          points.push(x, y);
        }
      } else {
        // Joined in the order of time, and only where the two samples follow one another in both series with nothing missing between.
        let now = null, before = -2;
        for (const k of rows) {
          const x = xAt + xPer * a.v[pairs.a[k]], y = scale.yAt + scale.yPer * b.v[pairs.b[k]];
          const follows = !apart && now && k === before + 1 && pairs.a[k] - pairs.a[k - 1] <= 1 && pairs.b[k] - pairs.b[k - 1] <= 1;
          if (!follows) {
            if (now?.length === 2) points.push(now[0], now[1]);
            if (now?.length > 2) lines.push(now);
            now = [];
          }
          now.push(x, y);
          before = k;
        }
        if (now?.length === 2) points.push(now[0], now[1]);
        if (now?.length > 2) lines.push(now);
      }
      const stroke = theme.arms[part.arm];
      if (lines.length) marks.push(path(lines, stroke, { width: (ARM_WIDTHS[part.arm] ?? 2) - 0.6, cls: `ch-line ch-arm-${part.arm}` }));
      if (points.length) marks.push(dots(points, stroke, { r: many ? 1 : 1.5, cls: `ch-dots ch-arm-${part.arm}` }));
      found.push({ arm: part.arm, shift: part.shift, pairs, rows, a, b, many });
      const name = env.arms.length > 1 ? `${env.arms[part.arm].label}: ` : "";
      notes.push(`${name}${pairs.a.length.toLocaleString("en-US")} times are saved in both (${across.label} has ${pairs.ofA.toLocaleString("en-US")} saved samples, ${up.label} ${pairs.ofB.toLocaleString("en-US")}), compared exactly${rows.length < pairs.a.length ? `; ${rows.length.toLocaleString("en-US")} of them lie in the stretch of time shown` : ""}. A sample with no sample of the other at its own time is not drawn, and nothing is read between samples.${many ? " More pairs than the plot can join: each pixel that holds one is marked once." : ""}${apart ? ` ${[a.sampleOnly ? across.label : null, b.sampleOnly ? up.label : null].filter(Boolean).join(" and ")} ${a.sampleOnly && b.sampleOnly ? "are" : "is"} kept at ${a.sampleOnly && b.sampleOnly ? "their" : "its"} saved samples only: each pair is a mark of its own, and none is joined to the next.` : ""}`);
    }
    items.push(view(GUTTER, top, w, height, marks, { cls: "ch-plot" }));
    items.push(text(GUTTER + w / 2, top + height + 27, `${across.label}${across.unit && across.unit !== "1" ? ` (${across.unit})` : ""}`, theme.muted, { size: SMALL, anchor: "middle", cls: "ch-axis-name" }));
    /** Where the pair saved last at or before a time of a run's own stands, in the chart's pixels; null where there is none. */
    const markerAt = (arm, own) => {
      const one = found.find((item) => item.arm === arm);
      if (!one) return null;
      let low = 0, high = one.pairs.a.length;
      while (low < high) {
        const middle = (low + high) >> 1;
        if (one.a.t[one.pairs.a[middle]] <= own) low = middle + 1;
        else high = middle;
      }
      if (low === 0) return null;
      return { x: GUTTER + xAt + xPer * one.a.v[one.pairs.a[low - 1]], y: top + scale.yAt + scale.yPer * one.b.v[one.pairs.b[low - 1]], time: one.a.t[one.pairs.a[low - 1]] };
    };
    /** The sheet's time of the pair drawn nearest a place of the chart; null where none is drawn. */
    const timeNear = (x, y) => {
      let best = null, least = Infinity;
      for (const one of found) {
        for (const k of one.rows) {
          const dx = GUTTER + xAt + xPer * one.a.v[one.pairs.a[k]] - x, dy = top + scale.yAt + scale.yPer * one.b.v[one.pairs.b[k]] - y, far = dx * dx + dy * dy;
          if (far < least) (least = far), (best = one.a.t[one.pairs.a[k]] + one.shift);
        }
      }
      return best;
    };
    return { y: top + height + 32, plot: { x: GUTTER, y: top, w, h: height }, notes: [], markerAt, timeNear };
  }
}

/** The kinds, by the name each has in the address. */
export const KINDS = Object.freeze({ line: LineChart, strip: StripChart, rows: RowsChart, pair: PairChart });

/**
 * The kind a chart is drawn as where none is asked for, or one the table does not have: a strip where everything
 * charted is a category; a line where it is numbers that can share an axis; rows otherwise.
 */
export function defaultKind(rows, arms = 1) {
  if (rows.length && rows.every((row) => row.categories)) return "strip";
  return LineChart.refuses(rows, arms) ? "rows" : "line";
}
