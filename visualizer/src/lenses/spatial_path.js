// The path a body has taken, in the spatial replay's view (src/lenses/spatial.js;
// docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 10): where an entity has been, drawn through the run's own
// saved places, and what it met there, as the colour of a recorded quantity along it.
//
//   PathChoice   the lens's one: whether a path is drawn ("Path" on the card: none, so far, whole), of which entity,
//                and each arm's PathTrail, kept for as long as its run is shown, so that a change of colour, of scale
//                or of what is kept in the middle reads no place again
//   PathTrail    one arm's: an entity's saved places (src/spatial/places.js) as one line, joined straight from each
//                saved place to the next and broken where the run has no place between two
//   the words    what the legend and the card say of a path (pathLegend)
//
// What a path is, and is not. Its points are the run's saved places, each exactly where it was saved: nothing is
// smoothed, nothing is drawn between two of them but the straight line that joins them, and nothing joins two places
// the run has no body between (a masked place, a part not alive, a boundary of the stream, two samples further apart
// than the track allows). "So far" ends on the last saved place at or before the playhead, on the playhead's own
// side of an event: never on a place between two samples, which the run did not save. Every saved place is drawn:
// no place is thinned away.
//
// Colour along it. Where "Colour by" names a quantity the run records for the path's entity, each stretch between two
// saved places takes the colour, on the scale the view already made, of the quantity's value at the saved place the
// stretch ends at: its value at that place's time, read by the reader's own `sample`, so by the track's declared
// interpolation where the quantity is saved at other times, on the side of that time the place itself is on. A stretch
// that ends where no value stands is drawn in the look of no value. No colour is blended from one place to the next.
//
// What a frame costs: one search among the segments and the rows for the playhead's row (about twenty steps for two
// million places), two draw ranges set, and one move of the path's group; the lines' buffers are written when the
// places are read and when the colour changes, never at a frame. Held, a path costs 12 bytes a place for the line's
// points, 3 for its colours and 8 for the pair that joins it to the next, beside the 32 or 33 its places cost.

import * as T from "../three.js";
import { ReplayProblem } from "../spatial/contract.js";
import { noPlaces, pathEntities, placeSource, readPlaces, rowAt, stretchesOf } from "../spatial/places.js";
import { colourRead } from "./spatial_colour.js";
import { BLANK } from "./spatial_finish.js";
import { isMemberOf, numberOf, rowOf } from "./spatial_population.js";

// A member of a population (populations@1) has a path too (POPULATIONS.md, "How the view would draw it": a chosen member
// may show its trail): its saved places on its population's position track in the world, read at its row of each
// epoch's table (readMemberPlaces), or, for one of the followed few, the origin of its own frame where its own pose moves
// that frame in the world (placeSource's rule, its finer step). The same rules as an entity's: saved places only,
// joined only where its policy joins them. A population's tracks list no entities: the entities' own rule
// (src/spatial/places.js) is given the run without them, and a member's places are read here.

/** The run as src/spatial/places.js reads an entity's places: its entities, its frames and the tracks that list entities. */
const LISTED = new WeakMap();
function listedOf(run) {
  if (!LISTED.has(run)) LISTED.set(run, { entities: run.entities, frames: run.frames, tracks: new Map([...run.tracks].filter(([, track]) => Array.isArray(track.entities))) });
  return LISTED.get(run);
}

/** What a member is called: what its population calls one, and its number ("Body 17"). */
export function memberLabel(run, id) {
  const parts = id?.split?.(":") ?? [], population = run.populations?.get(parts[0]);
  return population ? `${population.of.label} ${numberOf(id)}` : id;
}

/** A part's name on the card and in the legend: an entity's label, or a member's. */
export const partLabel = (run, id) => run.entities.get(id)?.label ?? memberLabel(run, id);

/**
 * Which track records where a part is in the world: an entity's by its own rule (placeSource), or a member's: its own
 * pose, where one of the followed few has one that moves its frame in the world; else its population's position track
 * in the world's frame. { entity, track, role, place, label, member? } or { none } with the reason.
 */
export function sourceOf(run, id) {
  const parts = typeof id === "string" ? id.split(":") : [], population = parts.length === 2 ? run.populations?.get(parts[0]) : null;
  if (!population || !isMemberOf(id, population.id)) return placeSource(listedOf(run), id);
  const said = `“${memberLabel(run, id)}”`;
  // One of the followed few: the origin of its own frame, moved in the world by its own pose.
  for (const track of run.tracks.values()) {
    if (track.kind !== "rigid_pose" || !track.frames || !track.entities?.includes(id)) continue;
    const frameId = track.frames[track.entities.indexOf(id)], frame = run.frames.get(frameId)?.frame;
    if (!frame || frame.parent_frame_id !== "world" || frame.origin?.kind === "illustrative" || track.declared.origin?.kind === "illustrative") continue;
    return { entity: id, track, role: "position", place: track.frames.indexOf(frameId), label: track.label };
  }
  const position = [...run.tracks.values()].find((track) => track.kind === "position" && track.population === population);
  if (!position) return { none: `the run records no place of ${said}: its population has no position track` };
  if (position.declared.origin?.kind === "illustrative") return { none: `the position of ${said}, “${position.label}”, is an illustration` };
  if (position.frame && position.frame !== "world") return { none: `the position of ${said} is given in the frame “${position.frame}”, not in the world: its places in the world are not saved as they stand` };
  return { entity: id, track: position, role: "value", place: -1, member: numberOf(id), label: position.label };
}

/**
 * A member's saved places read whole from its population's position track, in the form `readPlaces` gives an entity's:
 * in each segment, its row of the table of the segment's epoch (none there: no place in that segment), each place where
 * it was saved, no place where its sample is masked or it is not alive by its row of the table (the reader's own rule).
 * Copied out of the run's store as each chunk is read; nothing is made for any other member.
 */
export async function readMemberPlaces(run, source) {
  const { track, entity, member } = source, store = run.store, population = track.population;
  if (!store || !population) return noPlaces(run, entity, "This run did not save it.");
  const segments = (run.streams.get(track.stream)?.segments ?? []).filter((segment) => track.entries.get(segment.id));
  const n = segments.reduce((sum, segment) => sum + segment.rows, 0);
  const t = new Float64Array(n), xyz = new Float64Array(3 * n), ok = new Uint8Array(n);
  const segs = new Int32Array(segments.length + 1), limits = new Uint8Array(segments.length), joins = new Float64Array(segments.length), spans = [];
  // A chunk of an array, held long enough to be copied in the turn it is found read.
  const chunkOf = async (id, k) => {
    let view = store.chunk(id, k);
    for (let tries = 0; !view && tries < 4; tries += 1) {
      await store.read(store.descriptor(id).chunks[k].resource);
      view = store.chunk(id, k);
    }
    if (!view) throw new ReplayProblem("resource.held", `${store.file}: the array ${JSON.stringify(id)} could not be held long enough to be read whole.`, store.file, `arrays.${id}`);
    return view;
  };
  // An epoch's table, read through the store as often as it must be.
  const tableOf = async (epochId) => {
    const epoch = population.epochOf(epochId);
    for (let tries = 0; tries < 4; tries += 1) {
      const needs = new Set(), table = population.tableOf(epoch, needs, new Set());
      if (table !== undefined) return table;
      for (const name of needs) await store.read(name);
    }
    return null;
  };
  let at = 0;
  for (const [g, segment] of segments.entries()) {
    const entry = track.entries.get(segment.id), policy = entry.policy?.value;
    segs[g] = at;
    limits[g] = segment.leftLimit ? 1 : 0;
    spans.push({ start: segment.start, end: segment.end, endInclusive: segment.endInclusive });
    joins[g] = policy === "linear" && Number.isFinite(entry.policy?.max_gap_s) ? entry.policy.max_gap_s : Infinity;
    for (const [k, chunk] of store.descriptor(segment.timeId).chunks.entries()) t.set(await chunkOf(segment.timeId, k), at + chunk.row_start);
    const table = await tableOf(entry.epoch), place = table ? rowOf(table.numbers, member) : -1;
    if (place >= 0) {
      const values = entry.arrays.value, mask = entry.arrays.validity, count = entry.count;
      for (const [k, chunk] of store.descriptor(values).chunks.entries()) {
        const view = await chunkOf(values, k);
        for (let row = 0; row < chunk.row_count; row += 1) for (let axis = 0; axis < 3; axis += 1) xyz[3 * (at + chunk.row_start + row) + axis] = view[row * count * 3 + 3 * place + axis];
      }
      if (mask) for (const [k, chunk] of store.descriptor(mask).chunks.entries()) {
        const view = await chunkOf(mask, k);
        for (let row = 0; row < chunk.row_count; row += 1) ok[at + chunk.row_start + row] = view[row * count + place];
      }
      else ok.fill(1, at, at + segment.rows);
      // No place outside its life, by its row of the table: a left-limit sample on the side before.
      for (let row = at; row < at + segment.rows; row += 1) if (ok[row] && population.aliveAt(member, t[row], limits[g] && row === at + segment.rows - 1 ? "before" : "at") !== true) ok[row] = 0;
    }
    at += segment.rows;
  }
  segs[segments.length] = n;
  const places = { runId: run.id, entity, trackId: track.id, stream: track.stream, n, t, xyz, ok, segs, spans, limits, joins, stretches: null, low: [Infinity, Infinity, Infinity], high: [-Infinity, -Infinity, -Infinity], note: null };
  for (let row = 0; row < n; row += 1) {
    if (!ok[row]) continue;
    for (let axis = 0; axis < 3; axis += 1) {
      const value = xyz[3 * row + axis];
      if (value < places.low[axis]) places.low[axis] = value;
      if (value > places.high[axis]) places.high[axis] = value;
    }
  }
  if (!(places.low[0] <= places.high[0])) (places.low = [0, 0, 0]), (places.high = [0, 0, 0]);
  places.stretches = stretchesOf(places);
  return places;
}

/** A part's saved places, read whole: an entity's (src/spatial/places.js), or a member's. */
const placesOf = (run, source) => (source.member !== undefined ? readMemberPlaces(run, source) : readPlaces(run, source));

/** How a path is drawn: `sofar`, up to the playhead; `whole`, all of it, the part still to come fainter. */
export const PATH_MODES = Object.freeze([Object.freeze({ id: "sofar", label: "So far" }), Object.freeze({ id: "whole", label: "Whole" })]);
/** How opaque the part of a whole path still to come is drawn. */
const AHEAD = 0.28;
/** A path is drawn two pixels wide whatever its distance: its line four times, each a pixel from the others. */
const NUDGES = Object.freeze([[0, 0], [1, 0], [0, 1], [1, 1]]);
/** How many saved places a value is read for before the reading gives the frame its turn. */
const SLICE = 4000;
const noRaycast = () => {};
const INK = { light: "#27313b", dark: "#dfe6ec" };

/**
 * A line's material that draws each stretch in one colour, its later end's (the last vertex of a line is the one a
 * flat colour is taken from), read from bytes written as the legend writes its colours; `nudge` moves it by pixels.
 */
function lineMaterial(opacity) {
  const material = new T.LineBasicMaterial({ vertexColors: true, transparent: opacity < 1, opacity, depthWrite: opacity >= 1 });
  material.userData.nudge = { value: new T.Vector2() };
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uNudge = material.userData.nudge;
    shader.vertexShader = shader.vertexShader
      .replace("#include <color_pars_vertex>", "flat varying vec3 vColor;\nuniform vec2 uNudge;")
      .replace("#include <color_vertex>", "vColor = mix(pow(color.rgb * 0.9478672986 + vec3(0.0521327014), vec3(2.4)), color.rgb * 0.0773993808, vec3(lessThanEqual(color.rgb, vec3(0.04045))));")
      .replace("#include <project_vertex>", "#include <project_vertex>\n\tgl_Position.xy += uNudge * gl_Position.w;");
    shader.fragmentShader = shader.fragmentShader.replace("#include <color_pars_fragment>", "flat varying vec3 vColor;");
  };
  material.customProgramCacheKey = () => "sp-path-flat";
  return material;
}

export class PathTrail {
  /** `places` are an entity's saved places read whole (src/spatial/places.js); `mode` one of PATH_MODES' ids. */
  constructor(run, places, { mode = "sofar", dark = false } = {}) {
    this.run = run;
    this.places = places;
    this.mode = mode;
    this.dark = dark;
    const { n, xyz, stretches, low, high } = places;
    // The line's points: each saved place, given from the middle of the places' own bounds so that 32-bit numbers
    // hold them, in the run's length unit. The group is moved and scaled at each frame; the points are never rewritten.
    this.base = [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, (low[2] + high[2]) / 2];
    const points = new Float32Array(3 * n);
    for (let row = 0; row < n; row += 1) for (let axis = 0; axis < 3; axis += 1) points[3 * row + axis] = xyz[3 * row + axis] - this.base[axis];
    // What joins them: a pair of rows for every two places of one unbroken stretch that follow one another.
    this.offsets = new Int32Array(stretches.length / 2 + 1); // the pairs before each stretch
    for (let k = 0; k < stretches.length / 2; k += 1) this.offsets[k + 1] = this.offsets[k] + Math.max(0, stretches[2 * k + 1] - stretches[2 * k] - 1);
    this.pairs = this.offsets[stretches.length / 2];
    const index = new Uint32Array(2 * this.pairs);
    for (let k = 0, at = 0; k < stretches.length / 2; k += 1) for (let row = stretches[2 * k] + 1; row < stretches[2 * k + 1]; row += 1, at += 2) (index[at] = row - 1), (index[at + 1] = row);
    this.colours = new Uint8Array(3 * n);
    const position = new T.BufferAttribute(points, 3), colour = new T.BufferAttribute(this.colours, 3, true), joined = new T.BufferAttribute(index, 1);
    // Two views of the same buffers: the part up to the playhead, and the part still to come.
    this.past = new T.BufferGeometry();
    this.ahead = new T.BufferGeometry();
    for (const geometry of [this.past, this.ahead]) {
      geometry.setAttribute("position", position);
      geometry.setAttribute("color", colour);
      geometry.setIndex(joined);
    }
    this.group = new T.Group();
    this.materials = [];
    const lines = (geometry, opacity, order) =>
      NUDGES.map((nudge) => {
        const material = lineMaterial(opacity), line = new T.LineSegments(geometry, material);
        material.userData.by = nudge;
        line.frustumCulled = false; // its group is moved and scaled at each frame: it is drawn wherever it is
        line.raycast = noRaycast; // a path is no part of the run to choose
        line.renderOrder = order;
        this.materials.push(material);
        this.group.add(line);
        return line;
      });
    this.drawnPast = lines(this.past, 1, 0);
    this.drawnAhead = lines(this.ahead, AHEAD, 1);
    this.row = -2; // the playhead's row last drawn up to
    this.valued = null; // { trackId, values, has }: the quantity's value at each saved place, where one colours the path
    this.scaleOf = null; // the scale those values are coloured on
    this.rgb = [0, 0, 0];
    this.paint(null, null);
    this.setMode(mode);
    this.past.setDrawRange(0, 0);
    this.ahead.setDrawRange(0, 2 * this.pairs);
  }

  /** How many joining pairs end at or before a row: what of the line is drawn so far when the playhead's row is that one. */
  pairsUpTo(row) {
    const stretches = this.places.stretches;
    let low = 0, high = stretches.length / 2;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (stretches[2 * middle] <= row) low = middle + 1;
      else high = middle;
    }
    if (low === 0) return 0;
    const k = low - 1, first = stretches[2 * k], last = stretches[2 * k + 1] - 1;
    return this.offsets[k] + Math.min(row, last) - first;
  }

  setMode(mode) {
    this.mode = mode;
    for (const line of this.drawnAhead) line.visible = mode === "whole";
  }

  /** The room the path is drawn in, across the arms' row, in the picture: [left, right], or null for no bound (one arm). */
  setRoom(room) {
    const planes = room ? [new T.Plane(new T.Vector3(1, 0, 0), -room[0]), new T.Plane(new T.Vector3(-1, 0, 0), room[1])] : null;
    for (const material of this.materials) {
      material.clippingPlanes = planes;
      material.needsUpdate = true;
    }
    this.room = room;
  }

  /** The screen changed: each copy of the line is a whole pixel from the others. */
  fit(scene) {
    const view = scene.view;
    if (!view?.camera) return;
    const height = view.height, width = height * (view.camera.aspect || 1);
    for (const material of this.materials) material.userData.nudge.value.set((2 * material.userData.by[0]) / width, (2 * material.userData.by[1]) / height);
  }

  /**
   * Draw the path at a time: up to the last saved place at or before it, on its side (and, for a whole path, the rest
   * fainter), about `origin` (a point of the world, in the run's length unit), at the scene's scale.
   */
  place(time, side, origin, scene) {
    const row = rowAt(this.places, time, side);
    if (row !== this.row) {
      this.row = row;
      const done = 2 * this.pairsUpTo(row);
      this.past.setDrawRange(0, done);
      this.ahead.setDrawRange(done, 2 * this.pairs - done);
    }
    const scale = scene.scale, base = this.base;
    this.group.scale.setScalar(scale);
    this.group.position.set((base[0] - origin[0]) * scale, (base[1] - origin[1]) * scale, (base[2] - origin[2]) * scale);
  }

  /** The rows the line is drawn through so far, stretch by stretch: for a test, and for nothing at a frame. */
  drawn(part = "past") {
    const geometry = part === "past" ? this.past : this.ahead, index = geometry.index.array, { start, count } = geometry.drawRange, found = [];
    for (let at = start; at < start + count; at += 2) {
      if (!found.length || found.at(-1).at(-1) !== index[at]) found.push([index[at]]);
      found.at(-1).push(index[at + 1]);
    }
    return found;
  }

  setTheme(dark) {
    this.dark = Boolean(dark);
    this.paint(this.valued, this.scaleOf);
  }

  /**
   * Colour the line: with `valued` ({ values, has }: a quantity's value at each saved place, and whether one stands
   * there) on `scale`, each place takes its value's colour, and one with no value the look of no value; with none,
   * the path's own ink. A stretch is drawn in the colour of the place it ends at.
   */
  paint(valued, scale) {
    this.valued = valued;
    this.scaleOf = scale;
    const { colours, rgb } = this, n = this.places.n;
    // The bytes are written as the legend writes a colour, in sRGB: the line's material reads them so.
    const plain = valued ? BLANK[this.dark ? "dark" : "light"][0] : INK[this.dark ? "dark" : "light"], bytes = [1, 3, 5].map((at) => parseInt(plain.slice(at, at + 2), 16));
    for (let row = 0; row < n; row += 1) {
      const found = valued && valued.has[row] ? scale.at(valued.values[row], rgb) : null;
      for (let axis = 0; axis < 3; axis += 1) colours[3 * row + axis] = found ? Math.round(Math.min(1, Math.max(0, rgb[axis])) * 255) : bytes[axis];
    }
    this.past.attributes.color.needsUpdate = true;
  }

  /** The colour a saved place is drawn in, as the legend writes a colour: "#rrggbb". */
  colourAt(row) {
    const c = this.colours;
    return `#${[0, 1, 2].map((axis) => c[3 * row + axis].toString(16).padStart(2, "0")).join("")}`;
  }

  dispose() {
    this.group.removeFromParent();
    this.past.dispose();
    this.ahead.dispose();
    for (const material of this.materials) material.dispose();
  }
}

/** What the page's address says of a path, read: { mode, entity } (entity null where it names none), or null. */
export function parsePath(text) {
  const [mode, ...rest] = String(text ?? "").split("@"), entity = rest.join("@");
  return PATH_MODES.some((item) => item.id === mode) ? { mode, entity: entity || null } : null;
}

export class PathChoice {
  /** `view` is the lens. */
  constructor(view) {
    this.view = view;
    this.mode = null; // "sofar", "whole", or null: no path
    this.entity = null; // whose
    this.wanted = null; // asked for before the runs were read (the page's address)
    this.refusal = null; // why the path last asked for is not drawn, in words
    this.trails = new Map(); // a run -> { entity, trail (null while it is read), note }
    this.reading = 0; // how many readings of places or of values are under way
    this.token = 0;
  }

  /** Whether places or a colour's values are still being read: the lens is not at rest until they are (its `pending`). */
  get busy() {
    return this.reading > 0;
  }

  /**
   * The parts a path can be drawn of: the entities with a recorded place in the world in every run shown, and a member of
   * a population where one is chosen (or its path is drawn): a population's members are never listed one by one.
   * [{ id, label }].
   */
  entities() {
    const arms = this.view.arms;
    if (!arms.length) return [];
    const found = pathEntities(listedOf(arms[0].run)).filter((entity) => arms.every((arm) => !sourceOf(arm.run, entity.id).none));
    const members = [this.view.chosenMember?.()?.member, this.entity].filter((id, k, all) => id && all.indexOf(id) === k && !arms[0].run.entities.get(id)); // the reader's `has` takes a member's form too: `get` is of declared entities
    for (const id of members) if (arms.every((arm) => !sourceOf(arm.run, id).none)) found.push({ id, label: memberLabel(arms[0].run, id) });
    return found;
  }

  /** Whose path is drawn where none is named: the part kept in the middle if it has one, else the first that has. */
  first() {
    const entities = this.entities();
    return (entities.find((entity) => entity.id === this.view.follow) ?? entities[0])?.id ?? null;
  }

  /**
   * Draw a path (`mode`: "sofar" or "whole") of an entity (its id; none: `first()`), or none (null). One that cannot
   * be drawn is not, and `refusal` says why. Asked before the runs are read, it is taken up once they are (`settle`).
   * Returns whether anything changed.
   */
  choose(mode, entity = null, ready = Boolean(this.view.built)) {
    if (!ready) {
      this.wanted = mode ? { mode, entity } : null;
      return false;
    }
    const before = `${this.mode}@${this.entity}`, said = this.refusal;
    this.refusal = null;
    if (!mode) (this.mode = null), (this.entity = null);
    else {
      const id = entity ?? this.entity ?? this.first(), run = this.view.arms[0]?.run;
      const known = PATH_MODES.some((item) => item.id === mode);
      const why = !known ? `this viewer draws a path “so far” or “whole”, not “${mode}”` : !id ? "no part of this run has a recorded place in the world" : (this.view.arms.map((arm) => sourceOf(arm.run, id).none).find(Boolean) ?? null);
      // The part is named where the reason is the part's: not where the way of drawing asked for is none of the viewer's.
      if (why) this.refusal = `No path is drawn${known && id && run?.entities.get(id) ? ` of ${run.entities.get(id).label}` : ""}: ${why}.`;
      this.mode = why ? null : mode;
      this.entity = why ? null : id;
    }
    for (const [run, held] of [...this.trails]) if (!this.mode || held.entity !== this.entity) this.drop(run);
    for (const held of this.trails.values()) held.trail?.setMode(this.mode);
    return `${this.mode}@${this.entity}` !== before || this.refusal !== said;
  }

  /** The runs shown are read (or others are shown): a path asked for meanwhile is taken up, and trails of runs no longer shown are let go. */
  settle() {
    const wanted = this.wanted ?? (this.mode ? { mode: this.mode, entity: this.entity } : null);
    this.wanted = null;
    for (const run of [...this.trails.keys()]) if (!this.view.arms.some((arm) => arm.run === run)) this.drop(run);
    if (wanted) {
      this.mode = this.entity = null;
      this.choose(wanted.mode, wanted.entity, true);
    }
  }

  /**
   * An arm's trail, or null where no path is drawn or its places are still being read: they are read once, and the
   * view is told when they are there (`pathRead`).
   */
  of(arm) {
    if (!this.mode) return null;
    const run = arm.run;
    if (!this.trails.has(run)) {
      const held = { entity: this.entity, trail: null, note: null }, token = this.token;
      this.trails.set(run, held);
      this.reading += 1;
      placesOf(run, sourceOf(run, this.entity))
        .then(
          (places) => {
            if (this.trails.get(run) !== held || token !== this.token) return;
            held.note = places.note ? `The path's places could not be read: ${places.note}` : null;
            held.trail = new PathTrail(run, places, { mode: this.mode, dark: Boolean(this.view.stage?.palette?.dark) });
          },
          (error) => {
            held.note = `The path's places could not be read: ${String(error?.says || error?.message || error)}`;
          }
        )
        .finally(() => {
          this.reading -= 1;
          if (this.trails.get(run) === held) this.view.pathRead?.();
        });
    }
    return this.trails.get(run).trail;
  }

  /**
   * Colour every trail by the quantity the view is coloured by, where the run records it for the path's entity: its
   * value at each saved place's time, on that place's side of it, by the reader's own `sample`. What the values need
   * is read as the playhead's own reading ahead is (never by a seek), a slice of places at a time, off the frame.
   */
  recolour() {
    const colouring = this.view.colouring;
    for (const [run, held] of this.trails) {
      const trail = held.trail;
      if (!trail) continue;
      const track = colouring ? run.tracks.get(colouring.trackId) : null;
      // One number of the path's own entity at each saved place: a quantity of one number, or the member chosen of one
      // that lists members, by the rule every coloured thing keeps (spatial_colour.js, colourRead).
      const asked = colourRead(track, colouring?.member), each = track?.members ? track.members.length : 1;
      // A member's value is its population's quantity at its row (the reader's `sample` by its id).
      const recorded = track?.population ? isMemberOf(held.entity, track.population.id) : Boolean(track?.entities?.includes(held.entity));
      const records = track && track.kind === "quantity" && !track.onPoints && (track.axis ?? "entity") === "entity" && asked.at >= 0 && recorded && track.layout?.value === each && Object.keys(track.layout).length === 1;
      if (!records) {
        held.unpainted = null;
        trail.paint(null, null);
        continue;
      }
      // What its values are kept under: the quantity, and the member where there are members.
      const key = track.members ? `${track.id}\n${colouring.member.member_id}` : track.id, current = () => this.view.colouring?.trackId === track.id && (!track.members || this.view.colouring.member?.member_id === colouring.member.member_id);
      if (trail.valued?.key === key) {
        trail.paint(trail.valued, colouring.scale); // the same values, on the scale as it now is (another theme)
        continue;
      }
      if (held.valuing === key) continue; // its values are on their way
      held.valuing = key;
      trail.paint(null, null); // its own ink until the values are there: never another quantity's colours
      this.reading += 1;
      this.valuesOf(run, track, trail.places, held.entity, () => this.trails.get(run) === held && current(), asked.ask(held.entity), key)
        .then((valued) => {
          if (!valued || this.trails.get(run) !== held || !current()) return;
          // A value that could not be read is not drawn as no value: the path keeps its own ink, and the card says why.
          held.unpainted = valued.unread ? `The path is not coloured by ${track.members ? `${track.label}: ${colouring.member.label}` : track.label}: its value at ${valued.unread.toLocaleString("en-US")} of the path's ${trail.places.n.toLocaleString("en-US")} saved places could not be read.` : null;
          if (!valued.unread) trail.paint(valued, this.view.colouring.scale);
        })
        .finally(() => {
          if (held.valuing === key) held.valuing = null;
          this.reading -= 1;
          this.view.pathPainted?.();
        });
    }
  }

  /**
   * A quantity's value at each of an entity's saved places (`ask`: what the reader is asked, the member chosen with
   * the entity where the quantity lists members; `key`: what the values are kept under): { trackId, key, values, has, unread }, or null where the
   * reading was overtaken. `unread` counts the places whose value could not be read (its resource did not come):
   * that is not "no value there", and a path with any is left in its own ink, with words that say so.
   */
  async valuesOf(run, track, places, entity, wanted, ask = { entity }, key = track.id) {
    const { n, t, segs, limits } = places, values = new Float64Array(n), has = new Uint8Array(n), needs = new Set(), keep = new Set();
    let g = 0, unread = 0;
    for (let row = 0; row < n; row += 1) {
      while (row >= segs[g + 1]) g += 1;
      // A place that is the state just before a boundary is read on that side of its time.
      const side = limits[g] && row === segs[g + 1] - 1 ? "before" : "at";
      let found = run.sample(track.id, t[row], side, ask);
      for (let tries = 0; found.status === "loading" && tries < 4; tries += 1) {
        needs.clear();
        run.touch(track.id, t[row], side, needs, keep);
        await Promise.all([...needs].map((name) => run.store.read(name).catch(() => {})));
        if (!wanted()) return null;
        found = run.sample(track.id, t[row], side, ask);
      }
      if (found.value !== undefined && Number.isFinite(found.value)) (values[row] = found.value), (has[row] = 1);
      else if (found.status === "loading") unread += 1; // not read, which is not the same as no value there
      if (row % SLICE === SLICE - 1) {
        await new Promise((resolve) => setTimeout(resolve, 0));
        if (!wanted()) return null;
      }
    }
    return { trackId: track.id, key, values, has, unread };
  }

  drop(run) {
    this.trails.get(run)?.trail?.dispose();
    this.trails.delete(run);
  }

  setTheme(dark) {
    for (const held of this.trails.values()) held.trail?.setTheme(dark);
  }

  /** What the page's address carries of the path: "sofar" or "whole", with "@<entity>" where more than one part has a path; null for none. */
  address() {
    if (!this.mode) return null;
    // A member of a population is always named: it is listed only while it is chosen, so the address alone keeps it.
    const member = this.entity && !this.view.arms[0]?.run.entities.get(this.entity);
    return member || this.entities().length > 1 ? `${this.mode}@${this.entity}` : this.mode;
  }

  /** What went unread, in words, for the card: an arm's places, or the values a colour needs. Each said once. */
  notes() {
    return [...new Set([...this.trails.values()].flatMap((held) => [held.note, held.unpainted]).filter(Boolean))];
  }

  dispose() {
    this.token += 1;
    for (const run of [...this.trails.keys()]) this.drop(run);
  }
}

/**
 * What the legend says of a path drawn: { items, stays, coloured, notes }, or null where none is. `stays` is what
 * stays in the legend's view: that the path is the run's saved places joined and, where a quantity colours it, what
 * its colour is. `coloured` is the rule of that colour in full (said also where the legend keeps to its shortest
 * words), and `notes` the rest; both scroll with the keys.
 */
export function pathLegend(view) {
  const paths = view.paths;
  if (!paths?.mode || !view.arms.length) return null;
  const run = view.arms[0].run, label = partLabel(run, paths.entity), colouring = view.colouring;
  const track = colouring ? run.tracks.get(colouring.trackId) : null, coloured = Boolean(track && [...paths.trails.values()].some((held) => held.trail?.valued?.trackId === track.id));
  return {
    items: [{ label: `The path of ${label}: its saved places, joined`, swatch: "sp-path", passive: true }],
    // The quantity's name, with the member's where one member of it colours the path.
    stays: [`The path is the run's saved places of ${label}, joined straight from each to the next.`, ...(coloured ? [`Its colour is the recorded ${track.members && colouring.member ? `${track.label}: ${colouring.member.label}` : track.label} where the body then was.`] : [])],
    coloured: coloured ? "Each stretch of the path takes the colour of the value at the saved place it ends at, read at that place's time by the quantity's own rule, and is grey where no value stands there." : null,
    notes: [
      "Nothing is drawn between two saved places but the straight line that joins them, and the line breaks where the run has no place between two: a missing place, a part not alive, or a boundary where its state may jump.",
      paths.mode === "whole" ? "All of the path is drawn: the part still to come is fainter." : "The path is drawn up to the last saved place at or before the playhead.",
      ...(view.arms.length > 1 ? [view.comparing?.overlaid ? "Both runs' paths are drawn in one space, as the package says their places share one world." : "Each run's path is drawn within its own run's room in the picture."] : []),
      "A path is two pixels wide whatever its distance: it has no width in the run.",
    ],
  };
}
