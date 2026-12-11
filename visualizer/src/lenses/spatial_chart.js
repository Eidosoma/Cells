// The card's chart of a quantity over a run (src/lenses/spatial.js; docs/spatial_replay_v2/SPECIFICATION.md, section
// 13.2, "linked plot cursor"): its saved samples read whole, once for each run and track, and drawn as they are, with
// the playhead's cursor, the run's events, and a press that seeks.
//
//   Series        the samples of a track read whole, held while the arms that read them are shown
//                 (src/spatial/series.js, which has the kernels the charts draw with)
//   SpatialChart  one small chart on the card: its figure, made once, and its cursor moved at each time
//   domOf         a chart's marks (src/charts/scene.js) as elements of the page
//
// A held value is drawn as steps; a value its policy joins as its saved samples joined; a value kept at its saved
// samples only as a mark at each sample, with nothing between; a category as a strip of its states. A masked sample
// and a boundary between segments break a line. Nothing between samples is made up.
// A series of any length is charted: where its samples outnumber the chart's pixel columns, each column draws the
// least and the greatest saved value in it, and the chart says so.
//
// The workbench (spatial_workbench.js) draws as many charts as asked, of every kind (src/charts/kinds.js), from the
// same series.

import { h, svg } from "../ui/dom.js";
import { THEMES, dots, elementOf, group, path, rect } from "../charts/scene.js";
import { Series, extentOf, strip, trace } from "../spatial/series.js";
import { number, seconds } from "./spatial_words.js";
import { sampledName } from "../spatial/fields.js";

export { Series };

/** The samples of one run past which the card's chart is drawn when asked for, and not as the card is built. */
export const EAGER = 200_000;
/** How wide the card's chart draws a line (its stylesheet's `.sp-line`), and so a column's mark of saved samples. */
const LINE = 1.8;

/** A tree of SVG elements (src/charts/scene.js: treeOf, elementOf) as elements of the page. No markup is parsed: each element is made, and each word put in as text. */
export function domOf(tree) {
  const { xmlns, ...attrs } = tree.attrs; // the page's elements are made in SVG's namespace already
  return svg(tree.tag, attrs, ...tree.children.map((child) => (typeof child === "string" ? child : domOf(child))));
}

/**
 * One chart of a track of one number over the playhead's time, an arm's line for each run in `runs` (in the arms'
 * order: their colours are the card's), with the events and the stretches of events known only within an interval.
 * `player` gives the playhead's start, end and time; `seek(time)` is called with the time pressed; `at(k, time)` puts a
 * time of the k-th run on the playhead's (src/spatial/lineup.js: runs lined up at an event), the same by default;
 * `dark` is the page's theme, for a category's tones. Its element is `element`; `move(time)` moves its cursor. A
 * quantity that lists members is charted for one, `member` ({ member_id, label }), which its caption names.
 *
 * Beside the arms, a chart may read their cases' repeats (src/lenses/spatial_compare.js: chartRuns): `tones` gives each
 * run's tone (its arm's: 0 or 1; by default its place), `trackIds` the track it reads in each run (a comparison may pair
 * a track with another of another id; by default the track's own), `shown` which runs are the ones in space (drawn the
 * wider: by default all), and `notes` what was left out, said under the chart.
 */
export class SpatialChart {
  constructor({ track, member = null, runs, series, player, seek, at = (k, time) => time, dark = false, tones = null, trackIds = null, shown = null, notes: told = [] }) {
    const trackOf = (k) => trackIds?.[k] ?? track.id;
    // Each run's classes: its tone's (the arm's), and, for a repeat not shown in space, a finer line.
    const armOf = (k) => `sp-arm-${tones?.[k] ?? k}${shown?.[k] === false ? " sp-repeat-line" : ""}`;
    const W = 220, H = 64, PAD = 4;
    const start = player.start, end = player.end;
    const x = (time) => PAD + ((W - 2 * PAD) * (time - start)) / (end - start || 1);
    this.x = x;
    this.states = []; // a category's stretches as drawn: { element, tone }, painted again when the theme changes
    // A quantity sampled from a field is named with its field (src/spatial/fields.js, sampledName): charted as recorded.
    const name = member ? `${track.label}: ${member.label}` : sampledName(runs.find((run) => run?.tracks.has(track.id)), track), memberId = member?.member_id ?? null;
    const pic = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${name} over the run` });
    const caption = h("figcaption", {}, name);
    // What the chart did that cannot be seen in it: said under it, where it did.
    const said = h("p", { class: "sp-chart-said", hidden: true });
    const cursor = (this.cursor = svg("line", { class: "sp-cursor", x1: x(player.time), x2: x(player.time), y1: 2, y2: H - 2 }));
    const put = (...items) => pic.insertBefore(domOf(elementOf(group(PAD, 0, items))), cursor);
    // How many samples the chart would read, the most of any run, told from the run's own index with nothing read.
    const saved = Math.max(0, ...runs.map((run, k) => {
      const mine = run.tracks.get(trackOf(k));
      return mine ? (run.streams.get(mine.stream)?.segments ?? []).reduce((sum, segment) => sum + (mine.entries.get(segment.id) ? segment.rows : 0), 0) : 0;
    }));
    const draw = () => Promise.all(runs.map((run, k) => series.read(run, trackOf(k), 0, memberId))).then((all) => {
      const extents = all.map(extentOf).filter((extent) => extent.count > 0);
      if (!extents.length) return caption.append(` · ${all.find((found) => found.note)?.note || "nothing saved"}`);
      const low = Math.min(...extents.map((extent) => extent.low)), high = Math.max(...extents.map((extent) => extent.high));
      const stretch = { from: start, to: end > start ? end : start + 1, width: W - 2 * PAD };
      const notes = [...told];
      if (track.categories) {
        // A category is a strip of its states for each run, one under another, each state in its tone with its word in the caption.
        const tones = THEMES[dark ? "dark" : "light"].tones, keys = Object.keys(track.categories), band = Math.max(1, Math.min(18, (H - 16) / all.length - 3));
        let mixed = 0;
        all.forEach((found, k) => {
          const drawn = strip(found, { ...stretch, shift: at(k, 0) }), top = 4 + k * (band + 3), items = [];
          const add = (from, wide, state) => {
            const tone = keys.indexOf(String(state)), item = rect(from, top, Math.max(1, wide), band, tone >= 0 && tone < tones.length ? tones[tone] : "currentColor", { cls: `sp-state ${armOf(k)}${Number.isNaN(state) ? " sp-state-mixed" : ""}` });
            items.push(item);
            this.states.push({ item, tone });
          };
          for (let n = 0; n + 2 < drawn.spans.length; n += 3) add(drawn.spans[n], drawn.spans[n + 1], drawn.spans[n + 2]);
          for (let n = 0; n + 2 < drawn.ticks.length; n += 3) add(drawn.ticks[n], drawn.ticks[n + 1], drawn.ticks[n + 2]);
          mixed += drawn.mixed;
          const made = domOf(elementOf(group(PAD, 0, items)));
          [...made.children].forEach((element, n) => (this.states[this.states.length - items.length + n].element = element));
          pic.insertBefore(made, cursor);
        });
        caption.textContent = `${name} · ${keys.map((key) => track.categories[key]).join(", ")}`;
        if (mixed) notes.push("A pixel column that holds more than one state is drawn in grey.");
      } else {
        const yPer = -(H - 2 * PAD) / (high - low || 1), yAt = H - PAD - yPer * low;
        const kept = [];
        all.forEach((found, k) => {
          const drawn = trace(found, { ...stretch, shift: at(k, 0), yAt, yPer });
          if (drawn.sampled) {
            // Kept at its saved samples only: a mark at each sample (smaller where they stand close, a pixel left
            // between two while there is room, and never finer than the card's line), or a column's upright mark
            // where they outnumber the columns. No line.
            const r = drawn.dense ? LINE / 2 : Math.max(LINE / 2, Math.min(1.5, (stretch.width / Math.max(1, drawn.samples) - 1) / 2));
            drawn.close = !drawn.dense && drawn.samples > 0 && stretch.width / drawn.samples - 2 * r < 1 - 1e-9;
            put(...(drawn.lines.length ? [path(drawn.lines, "currentColor", { width: LINE, cls: `sp-marks ${armOf(k)}` })] : []), ...(drawn.dots.length ? [dots(drawn.dots, "currentColor", { r, cls: `sp-marks ${armOf(k)}` })] : []));
            if (drawn.samples) kept.push(drawn);
            return;
          }
          put(path(drawn.lines, "currentColor", { cls: `sp-line ${armOf(k)}` }), ...(drawn.dots.length ? [dots(drawn.dots, "currentColor", { cls: `sp-dots ${armOf(k)}` })] : []));
          if (drawn.dense && !notes.length) notes.push(`More saved samples than pixel columns: each column draws the least and the greatest saved value in it.`);
        });
        if (kept.length) notes.push(`${kept.length < extents.length ? "One run keeps it" : "It is kept"} at its saved samples only: each saved sample is drawn as a mark at its time, and nothing between two of them.${kept.some((drawn) => drawn.close) ? " The marks stand less than a pixel apart here and run together to the eye." : ""}${kept.some((drawn) => drawn.dense) ? " Its samples outnumber the pixel columns: each column that holds samples is one upright mark from the least to the greatest saved value in it, and no column is joined to the next." : ""}`);
        caption.textContent = `${name} · ${number(low)}${low === high ? "" : ` to ${number(high)}`}${track.unit && track.unit !== "1" ? ` ${track.unit}` : ""}`;
      }
      const lacking = all.find((found) => found.note && found.n === 0 && runs.length > 1)?.note;
      if (lacking) notes.push(`One run: ${lacking}`);
      said.textContent = notes.join(" ");
      said.hidden = !notes.length;
    });
    // A short series is charted as the card is built, as before. A long one is charted when it is asked for: the card
    // is built whenever the view changes, and reading millions of samples is not what a card's building should cost.
    let ask = null;
    if (saved <= EAGER || series.has(runs, track.id, memberId)) draw();
    else ask = h("button", { type: "button", class: "sp-chart-ask", onclick: () => (ask.remove(), draw()) }, `Chart it: ${saved.toLocaleString("en-US")} saved samples to read`);
    for (const event of player.run?.events ?? []) pic.append(svg("line", { class: "sp-event", x1: x(event.time), x2: x(event.time), y1: H - 9, y2: H - 2 }));
    // An event known only within an interval is drawn as the stretch it lies in, never as a point.
    for (const span of player.run?.intervals ?? []) pic.append(svg("rect", { class: "sp-interval", x: x(span.earliest), width: Math.max(1, x(span.latest) - x(span.earliest)), y: 2, height: H - 4 }));
    pic.append(cursor);
    pic.addEventListener("click", (event) => {
      const box = pic.getBoundingClientRect(); // `event.x` is where the press was in the window, as the box is given
      seek(start + ((end - start) * Math.min(1, Math.max(0, (event.x - box.left) / box.width - PAD / W))) / (1 - (2 * PAD) / W));
    });
    this.element = h("figure", { class: "sp-chart" }, caption, pic, h("div", {}, h("span", {}, seconds(start)), h("span", {}, seconds(end))), ask, said);
  }

  /** The cursor at the playhead's time. */
  move(time) {
    this.cursor.setAttribute("x1", this.x(time));
    this.cursor.setAttribute("x2", this.x(time));
  }

  /** A category's tones are the theme's: painted again when it changes. */
  restyle(dark) {
    const tones = THEMES[dark ? "dark" : "light"].tones;
    for (const { element, tone } of this.states) if (element && tone >= 0 && tone < tones.length) element.setAttribute("fill", tones[tone]);
  }
}
