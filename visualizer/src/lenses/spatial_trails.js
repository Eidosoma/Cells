// Every body's trail at once, in the spatial replay's view (revision 2.0; docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md,
// sections 10 and 16): where every body of the chosen body's type has been, or every member of its population, drawn
// together in one draw, with the chosen body's standing out.
//
//   TrailsChoice  the lens's one: whether trails are drawn (`trails=` in the page's address), how much of each ("last": the
//                 last stretch before the playhead, as long as the exchange's stretch; "sofar": the whole path so far;
//                 "whole": the whole run's), of whose kind, and each arm's CrowdTrails
//   CrowdTrails   one arm's: every body's saved places (src/spatial/places.js, readPlaces: the reader's own rule, a
//                 member's by `run.memberRows` and `run.lifeOf`) in one line buffer, joined only within each body's
//                 unbroken stretches (stretchesOf: never across a gap, a masked place, a part not alive or a segment's
//                 edge), each place carrying its row, so that the card draws only the pairs whose two rows lie in the trail
//
// Every rule of a part's path (section 10) holds for each trail: saved places only, joined straight where the run has
// the body between them, nothing smoothed, nothing thinned. A trail of "the last stretch" holds the saved places whose
// times lie in (playhead - length, playhead], and ends on the playhead's own saved row, on its side of an event.
//
// What a frame costs: one search among the shared rows for the playhead's row and one for the trail's first, and two
// numbers given to the card; nothing is made and no buffer written. What it holds on the card: 12 bytes a place for its
// point, 3 for its colour and 4 for its row, and 8 for each pair that joins two (about 27 bytes a place).

import * as T from "../three.js";
import { readPlacesMany, rowAt } from "../spatial/places.js";
import { BLANK } from "./spatial_finish.js";
import { partLabel, sourceOf } from "./spatial_path.js";
import { rowOf } from "./spatial_population.js";

/** How a trail is drawn: the last stretch before the playhead, the path so far, or the whole run's. */
export const TRAIL_MODES = Object.freeze([Object.freeze({ id: "last", label: "The last stretch" }), Object.freeze({ id: "sofar", label: "So far" }), Object.freeze({ id: "whole", label: "The whole run" })]);
/** How opaque the other bodies' trails are drawn beside the chosen body's. */
const OTHERS = 0.42;
const INK = { light: "#27313b", dark: "#dfe6ec" };
const noRaycast = () => {};
/** Bytes a place holds on the card: its point, its colour, its row, and the pair that joins it to the next. */
export const PLACE_BYTES = 12 + 3 + 4 + 8;

/** A line material whose stretches are drawn only where both their rows lie in the trail (uFrom to uTo), each in its later end's colour. */
function trailMaterial(opacity) {
  const material = new T.LineBasicMaterial({ vertexColors: true, transparent: opacity < 1, opacity, depthWrite: opacity >= 1 });
  material.userData.rows = { from: { value: 0 }, to: { value: -1 } };
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uSpFrom = material.userData.rows.from;
    shader.uniforms.uSpTo = material.userData.rows.to;
    shader.vertexShader = shader.vertexShader
      .replace("#include <color_pars_vertex>", "flat varying vec3 vColor;\nattribute float aSpRow;\nflat varying float vSpRow;")
      .replace("#include <color_vertex>", "vColor = mix(pow(color.rgb * 0.9478672986 + vec3(0.0521327014), vec3(2.4)), color.rgb * 0.0773993808, vec3(lessThanEqual(color.rgb, vec3(0.04045))));\nvSpRow = aSpRow;");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <color_pars_fragment>", "flat varying vec3 vColor;\nflat varying float vSpRow;\nuniform float uSpFrom;\nuniform float uSpTo;")
      .replace("void main() {", "void main() {\n\tif (vSpRow - 1.0 < uSpFrom - 0.5 || vSpRow > uSpTo + 0.5) discard;");
  };
  material.customProgramCacheKey = () => "sp-trails-rows";
  return material;
}

/** The bodies of the chosen body's kind in a run: every entity of its type with a recorded place, or every member of its population. */
export function bodiesLike(run, id) {
  const entity = run.entities.get(id);
  if (entity) return [...run.entities.values()].filter((one) => one.type === entity.type && !sourceOf(run, one.id).none).map((one) => one.id);
  const [population] = String(id ?? "").split(":"), reader = run.populations?.get(population);
  if (!reader) return [];
  const numbers = new Set();
  for (const epoch of reader.epochs) {
    const found = run.population(population, epoch.start_s, "at");
    if (found.status === "read" && found.epoch === epoch.epoch_id) for (const number of found.numbers) numbers.add(number);
  }
  return [...numbers].sort((a, b) => a - b).map((number) => `${population}:${number}`);
}

export class CrowdTrails {
  /** `bodies` [{ id, places }] read whole, every body's places on one stream (the same rows); `chosen` the body that stands out. */
  constructor(run, bodies, { dark = false } = {}) {
    this.run = run;
    this.bodies = bodies;
    this.dark = dark;
    const n = bodies[0]?.places.n ?? 0, count = bodies.length;
    this.rows = bodies[0]?.places ?? null; // the shared rows: their times, segments and sides (rowAt)
    this.n = n;
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
    for (const { places } of bodies) for (let a = 0; a < 3; a += 1) (low[a] = Math.min(low[a], places.low[a])), (high[a] = Math.max(high[a], places.high[a]));
    this.base = low[0] <= high[0] ? [0, 1, 2].map((a) => (low[a] + high[a]) / 2) : [0, 0, 0];
    this.low = low;
    this.high = high;
    const points = new Float32Array(3 * n * count), rows = new Float32Array(n * count);
    this.colours = new Uint8Array(3 * n * count);
    this.pairStart = new Int32Array(count + 1);
    let pairs = 0;
    for (const [b, { places }] of bodies.entries()) {
      const at = b * n;
      for (let r = 0; r < n; r += 1) {
        rows[at + r] = r;
        for (let a = 0; a < 3; a += 1) points[3 * (at + r) + a] = places.xyz[3 * r + a] - this.base[a];
      }
      this.pairStart[b] = pairs;
      const s = places.stretches;
      for (let k = 0; k < s.length; k += 2) pairs += Math.max(0, s[k + 1] - s[k] - 1);
    }
    this.pairStart[count] = pairs;
    const index = new Uint32Array(2 * pairs);
    for (const [b, { places }] of bodies.entries()) {
      const s = places.stretches, at = b * n;
      let o = 2 * this.pairStart[b];
      for (let k = 0; k < s.length; k += 2) for (let r = s[k] + 1; r < s[k + 1]; r += 1) (index[o++] = at + r - 1), (index[o++] = at + r);
    }
    this.pairs = pairs;
    this.places = n * count;
    const position = new T.BufferAttribute(points, 3), colour = new T.BufferAttribute(this.colours, 3, true), row = new T.BufferAttribute(rows, 1), joined = new T.BufferAttribute(index, 1);
    // Two views of the same buffers: every body's, faint; and the chosen body's own pairs, drawn again in full.
    this.all = new T.BufferGeometry();
    this.own = new T.BufferGeometry();
    for (const geometry of [this.all, this.own]) {
      geometry.setAttribute("position", position);
      geometry.setAttribute("color", colour);
      geometry.setAttribute("aSpRow", row);
      geometry.setIndex(joined);
    }
    this.group = new T.Group();
    this.group.name = "trails";
    this.materials = [trailMaterial(OTHERS), trailMaterial(1)];
    this.lines = [new T.LineSegments(this.all, this.materials[0]), new T.LineSegments(this.own, this.materials[1])];
    this.lines.forEach((line, k) => ((line.frustumCulled = false), (line.raycast = noRaycast), (line.renderOrder = k), this.group.add(line)));
    this.own.setDrawRange(0, 0);
    this.chosen = -1;
    this.from = 0;
    this.to = -1;
    this.valued = null;
    this.scaleOf = null;
    this.rgb = [0, 0, 0];
    this.paint(null, null);
  }

  /** The body that stands out (its id), or none: its own pairs drawn again in full. */
  choose(id) {
    const b = this.bodies.findIndex((one) => one.id === id);
    this.chosen = b;
    this.own.setDrawRange(b < 0 ? 0 : 2 * this.pairStart[b], b < 0 ? 0 : 2 * (this.pairStart[b + 1] - this.pairStart[b]));
  }

  /** The trail's rows at a time: from the first saved row of the trail to the playhead's own, by the choice's mode. */
  place(time, side, origin, scene) {
    const choice = this.choice, rows = this.rows;
    let from = 0, to = -1;
    if (rows && rows.n) {
      if (choice.mode === "whole") to = rows.n - 1;
      else {
        to = rowAt(rows, time, side);
        if (choice.mode === "last") {
          const start = time - choice.lengthOf(), t = rows.t;
          let low = 0, high = rows.n;
          while (low < high) {
            const middle = (low + high) >> 1;
            if (t[middle] > start) high = middle;
            else low = middle + 1;
          }
          from = low;
        }
      }
    }
    if (from !== this.from || to !== this.to) {
      this.from = from;
      this.to = to;
      for (const material of this.materials) (material.userData.rows.from.value = from), (material.userData.rows.to.value = to);
    }
    const scale = scene.scale, base = this.base;
    this.group.scale.setScalar(scale);
    this.group.position.set((base[0] - origin[0]) * scale, (base[1] - origin[1]) * scale, (base[2] - origin[2]) * scale);
  }

  fit() {
    return false;
  }

  setRoom(room) {
    const planes = room ? [new T.Plane(new T.Vector3(1, 0, 0), -room[0]), new T.Plane(new T.Vector3(-1, 0, 0), room[1])] : null;
    for (const material of this.materials) (material.clippingPlanes = planes), (material.needsUpdate = true);
  }

  setTheme(dark) {
    this.dark = Boolean(dark);
    this.paint(this.valued, this.scaleOf);
  }

  /** Each place's colour: its value's on the shared scale where a quantity colours the trails (`valued`: { values, has }), else the ink. */
  paint(valued, scale) {
    this.valued = valued;
    this.scaleOf = scale;
    const plain = valued ? BLANK[this.dark ? "dark" : "light"][0] : INK[this.dark ? "dark" : "light"], bytes = [1, 3, 5].map((at) => parseInt(plain.slice(at, at + 2), 16)), c = this.colours;
    for (let p = 0; p < this.places; p += 1) {
      const found = valued && valued.has[p] ? scale.at(valued.values[p], this.rgb) : null;
      for (let a = 0; a < 3; a += 1) c[3 * p + a] = found ? Math.round(Math.min(1, Math.max(0, this.rgb[a])) * 255) : bytes[a];
    }
    this.all.attributes.color.needsUpdate = true;
  }

  /** The pairs drawn now of one body (its place among the bodies), as [row before, row] each: for a check, never at a frame. */
  drawn(b) {
    const out = [], index = this.all.index.array, n = this.n;
    for (let o = 2 * this.pairStart[b]; o < 2 * this.pairStart[b + 1]; o += 2) {
      const r = index[o + 1] - b * n;
      if (r - 1 >= this.from && r <= this.to) out.push([r - 1, r]);
    }
    return out;
  }

  /** What it holds on the card, in bytes. */
  get bytes() {
    return 19 * this.places + 8 * this.pairs;
  }

  dispose() {
    this.group.removeFromParent();
    this.all.dispose();
    this.own.dispose();
    for (const material of this.materials) material.dispose();
  }
}

/** What the page's address says of trails, read: { mode, entity }, or null. */
export function parseTrails(text) {
  const [mode, ...rest] = String(text ?? "").split("@");
  return TRAIL_MODES.some((item) => item.id === mode) ? { mode, entity: rest.join("@") || null } : null;
}

export class TrailsChoice {
  constructor(view) {
    this.view = view;
    this.mode = null; // "last", "sofar", "whole", or null: no trails
    this.entity = null; // the body whose kind is drawn
    this.wanted = null;
    this.refusal = null;
    this.hinted = null; // what of a package's hint for them is left out for a run shown (spatial_hints.js): { entity, notes }, until chosen again
    this.held = new Map(); // a run -> { key, trails (null while read), note, count }
    this.reading = 0;
    this.token = 0;
  }

  get busy() {
    return this.reading > 0;
  }

  /** The last stretch's length: the exchange's, so that the trail and the marks speak of one stretch. */
  lengthOf() {
    return this.view.exchanges?.lengthOf() ?? 1;
  }

  /** Draw trails (`mode`) of every body of the kind of `entity` (none: the part chosen), or none (null). */
  choose(mode, entity = null, ready = Boolean(this.view.built)) {
    if (!ready) {
      this.wanted = mode ? { mode, entity } : null;
      return false;
    }
    const before = `${this.mode}@${this.entity}`, said = this.refusal;
    this.refusal = null;
    this.hinted = null;
    if (!mode) (this.mode = null), (this.entity = null);
    else {
      const named = entity ?? this.entity ?? this.view.chosenPart?.() ?? null, run = this.view.arms[0]?.run;
      const known = TRAIL_MODES.some((item) => item.id === mode), like = named && run ? bodiesLike(run, named) : [];
      const why = !known ? `this viewer draws a trail of the last stretch, so far or of the whole run, not “${mode}”` : !named ? "choose a body first: the trails are of every body of its kind" : like.length < 1 ? `no body of the kind of ${partLabel(run, named)} has a recorded place in the world` : null;
      if (why) this.refusal = `No trails are drawn: ${why}.`;
      this.mode = why ? null : mode;
      this.entity = why ? null : named;
    }
    for (const run of [...this.held.keys()]) if (!this.mode || this.held.get(run).entity !== this.entity) this.drop(run);
    return `${this.mode}@${this.entity}` !== before || this.refusal !== said;
  }

  settle() {
    const wanted = this.wanted ?? (this.mode ? { mode: this.mode, entity: this.entity } : null);
    this.wanted = null;
    for (const run of [...this.held.keys()]) if (!this.view.arms.some((arm) => arm.run === run)) this.drop(run);
    if (wanted) {
      this.mode = this.entity = null;
      this.choose(wanted.mode, wanted.entity, true);
    }
  }

  /** An arm's trails, or null while their places are read (they are read once, and the view told: `trailsRead`). */
  of(arm) {
    if (!this.mode) return null;
    const run = arm.run;
    if (!this.held.has(run)) {
      const held = { entity: this.entity, trails: null, note: null, count: 0 }, token = this.token;
      this.held.set(run, held);
      this.reading += 1;
      this.read(run, this.entity)
        .then(
          (bodies) => {
            if (this.held.get(run) !== held || token !== this.token) return;
            held.count = bodies.length;
            const n = bodies[0]?.places.n ?? 0, apart = bodies.filter((one) => one.places.n !== n || one.places.trackId !== bodies[0].places.trackId);
            if (apart.length) held.note = `${apart.length} of the ${bodies.length} bodies are saved on another stream: not drawn among these trails.`;
            const shared = bodies.filter((one) => !apart.includes(one) && !one.places.note);
            if (!shared.length) return void (held.note ??= "No body of its kind has a saved place to draw.");
            held.trails = new CrowdTrails(run, shared, { dark: Boolean(this.view.stage?.palette?.dark) });
            held.trails.choice = this;
          },
          (error) => (held.note = `The trails' places could not be read: ${String(error?.says || error?.message || error)}`)
        )
        .finally(() => {
          this.reading -= 1;
          if (this.held.get(run) === held) this.view.trailsRead?.();
        });
    }
    const trails = this.held.get(run).trails;
    trails?.choose(this.view.chosenPart?.() ?? this.entity);
    return trails;
  }

  /**
   * Every body's places of the kind of `entity`, read whole by the reader's own rule, in one call (readPlacesMany, the
   * view's third speed round): the bodies one track holds in one array read together, each chunk once for all of them; a
   * member of a population read by itself, as before. Each body's places are its own source's, in the sources' order.
   */
  async read(run, entity) {
    const ids = [], sources = [];
    for (const id of bodiesLike(run, entity)) {
      const source = sourceOf(run, id);
      if (source.none) continue;
      ids.push(id);
      sources.push(source);
    }
    const places = await readPlacesMany(run, sources);
    return ids.map((id, k) => ({ id, places: places[k] }));
  }

  /**
   * Colour every arm's trails by the quantity that colours the view, where it records one number of each body: each
   * place's value at its saved time (RunView.entitiesAt, every body's at once, once for each saved row), on the scale
   * the view made; else the trails' ink.
   */
  async recolour() {
    const colouring = this.view.colouring;
    for (const [run, held] of this.held) {
      const trails = held.trails;
      if (!trails) continue;
      const track = colouring ? run.tracks.get(colouring.trackId) : null;
      const one = track && track.kind === "quantity" && (track.axis ?? "entity") === "entity" && !track.members && Object.keys(track.layout ?? {}).length === 1 && track.layout.value === 1;
      if (!one) {
        trails.paint(null, null);
        continue;
      }
      const key = track.id;
      if (trails.valued?.key === key) {
        trails.paint(trails.valued, colouring.scale);
        continue;
      }
      if (held.valuing === key) continue;
      held.valuing = key;
      this.reading += 1;
      try {
        const valued = await this.valuesOf(run, track, trails);
        if (valued && this.view.colouring?.trackId === key && this.held.get(run) === held) trails.paint({ ...valued, key }, this.view.colouring.scale);
      } finally {
        held.valuing = null;
        this.reading -= 1;
        this.view.pathPainted?.();
      }
    }
  }

  /** Each place's value of a quantity of the bodies: { values, has }, read row by row (every body's at once). */
  async valuesOf(run, track, trails) {
    const { n, t, segs, limits } = trails.rows, count = trails.bodies.length, values = new Float64Array(n * count), has = new Uint8Array(n * count);
    const population = track.population?.id ?? null, places = trails.bodies.map((one) => (population ? Number(one.id.split(":")[1]) : (track.entities?.indexOf(one.id) ?? -1)));
    let g = 0;
    for (let r = 0; r < n; r += 1) {
      while (r >= segs[g + 1]) g += 1;
      const side = limits[g] && r === segs[g + 1] - 1 ? "before" : "at";
      let found = run.entitiesAt(track.id, t[r], side);
      for (let tries = 0; found.status === "loading" && tries < 4; tries += 1) {
        const needs = new Set(), keep = new Set();
        run.touch(track.id, t[r], side, needs, keep);
        await Promise.all([...needs].map((name) => run.store.read(name).catch(() => {})));
        found = run.entitiesAt(track.id, t[r], side);
      }
      if (!found.values) continue;
      for (let b = 0; b < count; b += 1) {
        const k = population ? (found.numbers ? rowOf(found.numbers, places[b]) : -1) : places[b];
        if (k < 0 || !found.valid?.[k]) continue;
        const value = found.values[k];
        if (Number.isFinite(value)) (values[b * n + r] = value), (has[b * n + r] = 1);
      }
    }
    return { values, has };
  }

  drop(run) {
    this.held.get(run)?.trails?.dispose();
    this.held.delete(run);
  }

  setTheme(dark) {
    for (const held of this.held.values()) held.trails?.setTheme(dark);
  }

  address() {
    return this.mode ? `${this.mode}@${this.entity}` : null;
  }

  /** What the card says of the trails: how many bodies, how many places, what they hold on the card; and what was not read. */
  words() {
    if (!this.mode) return null;
    const run = this.view.arms[0]?.run, held = [...this.held.values()], drawn = held.filter((one) => one.trails);
    if (!drawn.length) return held.some((one) => one.note) ? held.map((one) => one.note).filter(Boolean).join(" ") : "Their places are being read.";
    const bodies = drawn.reduce((sum, one) => sum + one.trails.bodies.length, 0), places = drawn.reduce((sum, one) => sum + one.trails.places, 0), bytes = drawn.reduce((sum, one) => sum + one.trails.bytes, 0);
    const how = this.mode === "last" ? `the last ${this.lengthOf()} s before the playhead` : this.mode === "sofar" ? "each path so far" : "each whole path";
    return `The trails of ${bodies} bodies of the kind of ${partLabel(run, this.entity)}: ${how}, ${places.toLocaleString("en-US")} saved places in one draw, ${(bytes / 1024).toFixed(1)} KiB on the card. The chosen body's is drawn in full, the others' fainter.${held.map((one) => (one.note ? ` ${one.note}` : "")).join("")}`;
  }

  dispose() {
    this.token += 1;
    for (const run of [...this.held.keys()]) this.drop(run);
  }
}
