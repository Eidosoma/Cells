// What the spatial replay's view says of a part chosen in it (src/lenses/spatial.js; docs/spatial_replay_v2/
// SPECIFICATION.md, section 13.5): the panel's words, at the playhead and in the run's own words, and the list of the
// parts the page's index gives.
//
// What can be chosen is a Picked: an entity of a run (PickedEntity), or one point of a curve, by its own id
// (PickedPoint), named as src/lenses/spatial_ids.js says. Both say the run and the run's time first, and the run's own
// declarations of detail last; each says what it is in between. Each says where the run records it at a time
// (`place`), from the reader's 64-bit numbers and never from the picture, and the inspector measures between two.

import { apply } from "../spatial/math.js";
import { DETAIL, STATUS, holds, number, seconds, stopped, valueWords } from "./spatial_words.js";
import { entityId, parseId, pointId } from "./spatial_ids.js";

const COUNTED = { individual: "One individual", aggregate: "An aggregate of many", context: "Context" };
const POINTS_LISTED = 60; // the points of a curve its panel lists at most; the rest are counted
const plainly = (text) => String(text ?? "").replace(/\.$/, "");

/**
 * Why a frame's place at a time is no recorded place, or null where it is one: every frame from it to the world is the
 * run's own, not drawn for context, and so is each track that moves one of them.
 */
function illustratedFrame(run, frameId) {
  for (let id = frameId, steps = 0; id && id !== "world" && steps < 64; steps += 1) {
    const frame = run.frames.get(id)?.frame;
    if (!frame) return `its frame “${id}” cannot be read`;
    if (frame.origin?.kind === "illustrative") return `its frame “${id}” is drawn for context${frame.origin.says ? ` (${plainly(frame.origin.says)})` : ""}`;
    const driver = run.tracks.get(frame.pose_track_id ?? frame.phase_attachment?.track_id);
    if (driver?.declared.origin.kind === "illustrative") return `its frame “${id}” is moved by “${driver.label}”, which is an illustration`;
    id = frame.parent_frame_id;
  }
  return null;
}

/** A point of a frame in the world at a time: { at } or { none } with the reason, from the reader's own frames. */
function inWorld(run, frameId, point, time, side) {
  if (!frameId || frameId === "world") return { at: [...point] };
  const frame = run.frame(frameId, time, side);
  return frame.available ? { at: apply(frame, point) } : { none: `its frame has no place at this time (${plainly(frame.reason)})` };
}

/** A part chosen in the view: of one arm, named by the page's id. */
class Picked {
  constructor(view, arm, id) {
    this.view = view;
    this.arm = arm;
    this.run = arm.run;
    this.id = id;
  }

  /**
   * Where the run records this part at a time, in the world's coordinates and the run's length unit: { at, what }, or
   * { none } with why there is no recorded place to measure from. Each part says its own.
   */
  place() {
    return { none: "the run records no place for it" };
  }

  /** What every panel says first: the run, and the time it is read at. */
  head(time, side) {
    return [
      ["Run", this.arm.label],
      ["Run time", `${seconds(time)}${side === "before" ? ", just before the event" : ""}`],
    ];
  }

  /** The panel the page shows (src/ui/panel.js), with the package's own words that its numbers are invented. */
  panel(label, facts, plain, more = {}) {
    const view = this.view;
    return { id: this.id, label, eyebrow: view.name, kind: "part", plain: view.pkg.example ? `${view.pkg.example.says}. Nothing here is a finding.` : plain, facts, sources: [], ...more };
  }

  /** An entity's life in the run, where it is born or retired in it. */
  life(entityId, time, side) {
    const life = this.run.entities.get(entityId).lifetime;
    if (life.birth_s === null && life.death_s === null) return [];
    return [["Its life in the run", `${life.birth_s === null ? "From the start" : `From ${seconds(life.birth_s)}`} ${life.death_s === null ? "to the end" : `until ${seconds(life.death_s)}`} · ${this.run.alive(entityId, time, side) ? "alive at the time shown" : "not alive at the time shown"}`]];
  }

  /**
   * What the run declares of its own detail for one entity (section 10.3): the entries that speak of the whole run, of
   * this entity, of one of its tracks or of one of its shapes, in the run's own words. Nothing is added to them but
   * the fields a reader should not miss: the model, what it holds for, the precision, and what is context only.
   */
  detailFacts(entityId, tracks, shapes) {
    const detail = this.run.view.detail ?? {};
    const named = (list, ids) => Array.isArray(list) && list.some((id) => ids.includes(id));
    const trackIds = tracks.map((track) => track.id), shapeIds = shapes.map((shape) => shape.representation_id);
    const applies = (entry) => entry.applies_to === "run" || named(entry.applies_to?.entities, [entityId]) || named(entry.applies_to?.tracks, trackIds) || named(entry.applies_to?.representations, shapeIds);
    const words = (entry) =>
      [stopped(entry.says), entry.model ? stopped(`Model: ${entry.model}`) : "", entry.validity ? stopped(`It holds for: ${entry.validity}`) : "", entry.precision ? stopped(`Precision: ${entry.precision}`) : "", entry.stage === "packaging" ? "Made when the package was packed, not by the run." : "", entry.context_only ? "Shown for context only." : ""].filter(Boolean).join(" ");
    return DETAIL.flatMap(([key, label]) => {
      const said = (detail[key] ?? []).filter(applies).map(words);
      return said.length ? [[label, said.join(" ")]] : [];
    });
  }
}

/** An entity of a run. */
class PickedEntity extends Picked {
  constructor(view, arm, id, entity) {
    super(view, arm, id);
    this.entity = entity;
  }

  get label() {
    return this.entity.label;
  }

  /**
   * An entity's recorded place: its recorded position where a position track records it, else the origin of its own
   * frame, where every frame from it to the world is the run's own. A curve's entity has no one place: its points have.
   */
  place(time, side) {
    const { run, entity } = this, id = entity.id;
    if (!run.alive(id, time, side)) return { none: `${entity.label} is not alive at this time` };
    // What places it, looked for once: a position track that records it, or a curve of its own.
    this.positionTrack ??= [...run.tracks.values()].find((track) => track.kind === "position" && track.entities.includes(id)) ?? null;
    this.curved ??= [...run.tracks.values()].some((track) => track.kind === "curve" && track.entities.includes(id));
    const position = this.positionTrack;
    if (position) {
      if (position.declared.origin.kind === "illustrative") return { none: `its position, “${position.label}”, is an illustration` };
      const why = illustratedFrame(run, position.frame);
      if (why) return { none: `its position is given in a frame that is no recorded place: ${why}` };
      const found = run.vector(position.id, time, side, { entity: id });
      if (!found.value) return { none: found.status === "loading" ? "it is being read" : `it has no recorded position at this time (${plainly(found.reason)})` };
      return { ...inWorld(run, position.frame, found.value, time, side), what: `its recorded position, “${position.label}”` };
    }
    if (this.curved) return { none: `the run records the points of ${entity.label}, not one place for it: choose one of its points` };
    if (!entity.frame_id || entity.frame_id === "world") return { none: `the run records no place for ${entity.label}: it has no position and no frame of its own` };
    const why = illustratedFrame(run, entity.frame_id);
    if (why) return { none: `the place of ${entity.label} is an illustration: ${why}` };
    const found = inWorld(run, entity.frame_id, [0, 0, 0], time, side);
    return { ...found, what: `the origin of its recorded frame, “${entity.frame_id}”` };
  }

  describe() {
    const { run, entity } = this, id = entity.id;
    const { time, side } = this.view.readAt(this.arm);
    const shapes = [...run.shapes.values()].filter((shape) => shape.entity_id === id);
    const tracks = [...run.tracks.values()].filter((track) => track.entities.includes(id));
    const drawn = shapes.length ? shapes.map((shape) => `${shape.kind}${shape.origin?.kind === "illustrative" ? " (an illustration)" : ""}`).join(", ") : "Not drawn";
    // Where one of the viewer's body models draws this entity in place of its shapes, the panel says so (spatial_body.js).
    const model = this.view.bodies?.wordsOf(this.arm, id, drawn) ?? null;
    const facts = [
      ...this.head(time, side),
      ["Kind", entity.type],
      ["Counted as", COUNTED[entity.instance_kind]],
      ["Drawn as", model ? model.drawn : drawn],
      ...tracks.map((track) => [track.label, `${valueWords(run, track, time, side, id).text} · ${track.declared.origin.kind}`]),
    ];
    // A value recorded at each point of this entity's curve, point by point, by the points' own ids.
    for (const track of tracks.filter((item) => holds(item) === "along")) {
      const along = run.along(track.id, time, side);
      if (!along.values) continue;
      const shown = along.ids.slice(0, 12).map((point, k) => `${point}: ${along.values[k] === null ? "missing" : (along.labels?.[k] ?? (Array.isArray(along.values[k]) ? `(${along.values[k].map(number).join(", ")})` : number(along.values[k])))}`);
      facts.push([`${track.label}, point by point`, `${shown.join(" · ")}${along.ids.length > 12 ? ` · and ${along.ids.length - 12} more` : ""}`]);
    }
    facts.push(...this.life(id, time, side));
    const frame = entity.frame_id ? run.frames.get(entity.frame_id)?.frame : null;
    if (frame?.phase_attachment) {
      const words = run.tracks.get(frame.phase_attachment.track_id)?.declared.direction_words;
      if (words) facts.push(["A positive angle turns", `${words.positive}, seen from ${words.seen_from}`]);
      if (frame.origin?.says) facts.push(["Where it is drawn", frame.origin.says]);
    }
    facts.push(...this.detailFacts(id, tracks, shapes));
    // A curve's points, each to be chosen by its own id: those of the epoch the time lies in.
    const opens = [];
    for (const track of tracks.filter((item) => item.kind === "curve")) {
      const curve = run.curve(track.id, time, side);
      if (!curve.ids) continue;
      const listed = curve.ids.slice(0, POINTS_LISTED);
      opens.push({ title: `${listed.length < curve.ids.length ? `The first ${listed.length} of its points` : "Its points"} at this time (${track.label})`, items: listed.map((point) => ({ id: pointId(run.id, track.id, point), label: `Point ${point}` })), count: curve.ids.length });
    }
    const plain = model ? model.plain : shapes.some((shape) => shape.origin?.kind === "illustrative") ? "Its shape is an illustration: the run records its motion and its quantities, not its form." : "";
    return this.panel(entity.label, facts, plain, { ...(opens.length ? { opens } : {}), ...(model ? { sections: model.sections } : {}) });
  }
}

/** One point of a curve, by its own id: its place and the values recorded at it, where the time's epoch has it. */
class PickedPoint extends Picked {
  constructor(view, arm, id, track, point) {
    super(view, arm, id);
    this.track = track; // the curve's track
    this.point = point;
    this.entity = arm.run.entities.get(track.entities[0]);
  }

  get label() {
    return `Point ${this.point} of ${this.entity.label}`;
  }

  /** A point's recorded place: where the curve's track records it at the time, where the time's epoch has it. */
  place(time, side) {
    const { run, track, point } = this;
    if (track.declared.origin.kind === "illustrative") return { none: `its curve, “${track.label}”, is an illustration` };
    const why = illustratedFrame(run, track.frame);
    if (why) return { none: `its curve's points are given in a frame that is no recorded place: ${why}` };
    const curve = run.curve(track.id, time, side), k = curve.ids ? curve.ids.indexOf(point) : -1;
    if (curve.status === "loading") return { none: "it is being read" };
    if (k < 0) return { none: curve.ids ? `${point} is not a point of the curve at this time` : `the curve has no recorded place at this time (${plainly(curve.reason)})` };
    if (!curve.points[k]) return { none: `${point} is missing from the run at this time` };
    return { ...inWorld(run, track.frame, curve.points[k], time, side), what: `its recorded place on the curve “${track.label}”` };
  }

  describe() {
    const { run, track, point, entity } = this;
    const { time, side } = this.view.readAt(this.arm);
    const unit = run.view.coordinates.length_unit;
    const curve = run.curve(track.id, time, side);
    const k = curve.ids ? curve.ids.indexOf(point) : -1;
    const facts = [...this.head(time, side), ["Of the curve", `${entity.label} (${track.label})`]];
    // The tracks recorded on this curve's points: its material frames and its quantities, each read at this point.
    const on = [...run.tracks.values()].filter((item) => item.onPoints && item.curve === track.id && item.kind !== "curve");
    if (curve.status === "loading") facts.push(["Its place", "Being read"]);
    else if (k < 0) facts.push(["Its place", curve.ids ? `Not a point of the curve at this time: its points then are those of its epoch ${curve.epoch}.` : `No value: ${stopped(curve.reason || "nothing was recorded at this time")}`]);
    else {
      const s = curve.s?.[k], coordinate = track.declared.material?.coordinate;
      facts.push(["Its epoch", `${curve.epoch}, point ${k + 1} of ${curve.ids.length}`]);
      if (s !== undefined && s !== null) facts.push(["Along its material", coordinate === "normalized" ? `${number(s)} of its length` : `${number(s)} ${track.declared.material.unit ?? ""}`.trim()]);
      const place = curve.points[k];
      facts.push([track.label, `${place ? `(${place.map(number).join(", ")}) ${unit}` : "No value: this point is missing from the run at this time"} · ${track.declared.origin.kind}`]);
      for (const item of on) {
        const found = item.kind === "material_frames" ? run.materialFrames(item.id, time, side) : run.along(item.id, time, side);
        const at = found.ids ? found.ids.indexOf(point) : -1;
        const value = at < 0 ? null : item.kind === "material_frames" ? found.orientations?.[at] : found.values?.[at];
        const itemUnit = item.unit && item.unit !== "1" ? ` ${item.unit}` : "";
        const text = value === null || value === undefined ? "No value" : item.kind === "material_frames" ? `(${value.map(number).join(", ")}) as x, y, z, w` : found.labels?.[at] ?? (Array.isArray(value) ? `(${value.map(number).join(", ")})${itemUnit}` : `${number(value)}${itemUnit}`);
        facts.push([item.label, `${text} · ${item.declared.origin.kind}`]);
      }
      // How the values were got from what was saved (section 13.5): the curve's, which the points of one epoch share.
      if (curve.status !== "unavailable") facts.push(["How its values were got", `${STATUS[curve.status]}${curve.sampleTime !== undefined ? `, saved at ${seconds(curve.sampleTime)}` : ""}`]);
    }
    facts.push(...this.life(entity.id, time, side));
    const shapes = [...run.shapes.values()].filter((shape) => shape.entity_id === entity.id);
    facts.push(...this.detailFacts(entity.id, [track, ...on], shapes));
    const opens = [{ title: "The curve it lies on", items: [{ id: entityId(run.id, entity.id), label: entity.label }], count: null }];
    return this.panel(`Point ${point}`, facts, "A point of a recorded curve, by its own id: its place and its values are the run's.", { opens });
  }
}

export class SpatialInspector {
  /** `view` is the lens: its arms, its `readAt(arm)`, its package (`pkg`) and its name (`name`), read as they are. */
  constructor(view) {
    this.view = view;
  }

  /** What an id names among the arms shown, as a Picked, or null. A point is named by its curve's track and its id, at any time. */
  find(id) {
    const named = parseId(id);
    const arm = named ? this.view.arms.find((item) => item.run.id === named.runId) : null;
    if (!arm) return null;
    if (named.pointId !== undefined) {
      const track = arm.run.tracks.get(named.trackId);
      const known = track?.kind === "curve" && [...track.entries.values()].some((entry) => entry?.ids?.includes(named.pointId));
      return known ? new PickedPoint(this.view, arm, id, track, named.pointId) : null;
    }
    const entity = arm.run.entities.get(named.entityId);
    return entity ? new PickedEntity(this.view, arm, id, entity) : null;
  }

  has(id) {
    return Boolean(this.find(id));
  }

  /** The parts of each arm, for the page's index: an arm's label over its parts where two are shown. */
  sections() {
    const view = this.view;
    return view.arms.map((arm) => ({ label: view.arms.length > 1 ? arm.label : "Parts", entities: [...arm.run.entities.values()].map((entity) => this.describe(entityId(arm.run.id, entity.id))).filter(Boolean) }));
  }

  describe(id) {
    return this.find(id)?.describe() ?? null;
  }

  /**
   * The distance at the playhead between the recorded places of two parts of one run (two Picked, from `find`), in the
   * run's length unit: { distance, unit, text }; or { text } alone, which says why nothing can be measured and gives no
   * number, where the two are in two runs or either has no recorded place (an illustration, or nothing recorded then).
   */
  measure(a, b) {
    if (!a || !b) return null;
    const names = `${a.label} and ${b.label}`;
    if (a.arm !== b.arm) return { text: `Nothing can be measured between ${names}: they are in two runs, each in a world of its own.` };
    const { time, side } = this.view.readAt(a.arm);
    const places = [a.place(time, side), b.place(time, side)];
    const why = places.map((place, k) => (place.none ? `${[a, b][k].label}: ${place.none}` : null)).filter(Boolean);
    if (why.length) return { text: `Nothing can be measured between ${names}, which needs a recorded place of each: ${why.join("; ")}.` };
    const [p, q] = places.map((place) => place.at), unit = a.run.view.coordinates.length_unit;
    const distance = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
    return { distance, unit, text: `${number(distance)} ${unit} between ${names} at ${seconds(time)}${side === "before" ? ", just before the event" : ""}: the distance between their recorded places (${a.label}: ${places[0].what}; ${b.label}: ${places[1].what}).` };
  }
}
