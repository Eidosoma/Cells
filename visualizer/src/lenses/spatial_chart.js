// The spatial replay's charts of a quantity over a run (src/lenses/spatial.js; docs/spatial_replay_v2/SPECIFICATION.md,
// section 13.2, "linked plot cursor"): its saved samples read whole, once for each run and track, and drawn as they
// are, with the playhead's cursor, the run's events, and a press that seeks.
//
//   Series        the samples of a track read whole, held while the arms that read them are shown
//   SpatialChart  one chart: its figure, made once, and its cursor moved at each time
//
// A held value is drawn as steps, any other as its saved samples joined, which is what they are; a masked sample and a
// boundary between segments break the line. Nothing between samples is made up.

import { h, svg } from "../ui/dom.js";
import { number, seconds } from "./spatial_words.js";

const SERIES_LIMIT = 200_000; // samples of one quantity a chart reads; a longer one is not charted here yet

/** The samples of tracks read whole, for the charts: each track of each run read once, and let go with the arms (`clear`). */
export class Series {
  constructor() {
    this.cache = new Map(); // "<run>\n<track>" -> a promise of { points, note }
  }

  clear() {
    this.cache.clear();
  }

  /**
   * One track of one run read whole: its saved samples as [time, value], a gap as null; of a quantity that lists members,
   * the member's whose id is given (`memberId`), at its place in this run's own list.
   */
  read(run, trackId, memberId = null) {
    const key = `${run.id}\n${trackId}\n${memberId ?? ""}`;
    if (!this.cache.has(key)) this.cache.set(key, this.whole(run, trackId, memberId, key)); // read once: who asks meanwhile waits for the same reading
    return this.cache.get(key);
  }

  async whole(run, trackId, memberId, key) {
    const track = run.tracks.get(trackId), store = run.store;
    const out = { points: [], note: null };
    const segments = run.streams.get(track?.stream)?.segments ?? [];
    const total = segments.reduce((sum, segment) => sum + (track.entries.get(segment.id) ? segment.rows : 0), 0);
    if (total > SERIES_LIMIT) return (out.note = "Too many samples to chart here yet."), out;
    const place = track?.members ? track.members.findIndex((member) => member.member_id === memberId) : 0; // the member's among the row's numbers
    if (place < 0) return (out.note = "this run's quantity does not list that member"), out;
    try {
      for (const segment of segments) {
        const entry = track.entries.get(segment.id);
        if (!entry) continue;
        const ids = [segment.timeId, entry.arrays.value, ...(entry.arrays.validity ? [entry.arrays.validity] : [])];
        for (const id of ids) for (const chunk of store.descriptor(id).chunks) await store.read(chunk.resource);
        if (out.points.length) out.points.push(null); // a boundary: the line is not drawn across it
        for (let row = 0; row < segment.rows; row += 1) {
          const time = store.row(segment.timeId, row), value = store.row(entry.arrays.value, row), flag = entry.arrays.validity ? store.row(entry.arrays.validity, row) : null;
          out.points.push(flag && !flag.values[flag.offset] ? null : [time.values[time.offset], value.values[value.offset + place]]);
        }
      }
    } catch (error) {
      out.note = String(error?.says || error?.message || error);
      if (error?.name === "AbortError") this.cache.delete(key); // cut short: read again when asked
    }
    return out;
  }
}

/**
 * One chart of a track of one number over the playhead's time, an arm's line for each run in `runs` (in the arms'
 * order: their colours are the card's), with the events and the stretches of events known only within an interval.
 * `player` gives the playhead's start, end and time; `seek(time)` is called with the time pressed; `at(k, time)` puts a
 * time of the k-th run on the playhead's (src/spatial/lineup.js: runs lined up at an event), the same by default. Its
 * element is `element`; `move(time)` moves its cursor. A quantity that lists members is charted for one, `member`
 * ({ member_id, label }), which its caption names.
 */
export class SpatialChart {
  constructor({ track, member = null, runs, series, player, seek, at = (k, time) => time }) {
    const W = 220, H = 64, PAD = 4;
    const start = player.start, end = player.end;
    const x = (time) => PAD + ((W - 2 * PAD) * (time - start)) / (end - start || 1);
    this.x = x;
    const name = member ? `${track.label}: ${member.label}` : track.label;
    const pic = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${name} over the run` });
    const caption = h("figcaption", {}, name);
    const cursor = (this.cursor = svg("line", { class: "sp-cursor", x1: x(player.time), x2: x(player.time), y1: 2, y2: H - 2 }));
    Promise.all(runs.map((run) => series.read(run, track.id, member?.member_id ?? null))).then((all) => {
      const values = all.flatMap((found) => found.points.filter(Boolean).map((point) => point[1]));
      if (!values.length) return caption.append(` · ${all.find((found) => found.note)?.note || "nothing saved"}`);
      const low = Math.min(...values), high = Math.max(...values);
      const y = (value) => H - PAD - ((H - 2 * PAD) * (value - low)) / (high - low || 1);
      const held = track.entries.values().next().value?.policy.value === "hold";
      all.forEach((found, k) => {
        let d = "", pen = false;
        for (const point of found.points) {
          if (!point) {
            pen = false;
            continue;
          }
          // A held value is drawn as steps; any other as the saved samples joined, which is what they are.
          const px = x(at(k, point[0])).toFixed(2), py = y(point[1]).toFixed(2);
          d += pen ? (held ? `H${px}V${py}` : `L${px} ${py}`) : `M${px} ${py}`;
          pen = true;
        }
        pic.insertBefore(svg("path", { class: `sp-line sp-arm-${k}`, d, fill: "none" }), cursor);
      });
      caption.textContent = `${name} · ${number(low)}${low === high ? "" : ` to ${number(high)}`}${track.unit && track.unit !== "1" ? ` ${track.unit}` : ""}`;
    });
    for (const event of player.run?.events ?? []) pic.append(svg("line", { class: "sp-event", x1: x(event.time), x2: x(event.time), y1: H - 9, y2: H - 2 }));
    // An event known only within an interval is drawn as the stretch it lies in, never as a point.
    for (const span of player.run?.intervals ?? []) pic.append(svg("rect", { class: "sp-interval", x: x(span.earliest), width: Math.max(1, x(span.latest) - x(span.earliest)), y: 2, height: H - 4 }));
    pic.append(cursor);
    pic.addEventListener("click", (event) => {
      const box = pic.getBoundingClientRect(); // `event.x` is where the press was in the window, as the box is given
      seek(start + ((end - start) * Math.min(1, Math.max(0, (event.x - box.left) / box.width - PAD / W))) / (1 - (2 * PAD) / W));
    });
    this.element = h("figure", { class: "sp-chart" }, caption, pic, h("div", {}, h("span", {}, seconds(start)), h("span", {}, seconds(end))));
  }

  /** The cursor at the playhead's time. */
  move(time) {
    this.cursor.setAttribute("x1", this.x(time));
    this.cursor.setAttribute("x2", this.x(time));
  }
}
