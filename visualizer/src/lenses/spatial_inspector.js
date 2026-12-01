// What the spatial replay's view says of a part chosen in it (src/lenses/spatial.js; docs/spatial_replay_v2/
// SPECIFICATION.md, section 13.5): the panel's words, at the playhead and in the run's own words, and the list of the
// parts the page's index gives.
//
// What can be chosen is a Picked: an entity of a run (PickedEntity), or one point of a curve, by its own id
// (PickedPoint), named as src/lenses/spatial_ids.js says. Both say the run and the run's time first, and the run's own
// declarations of detail last; each says what it is in between.

import { DETAIL, STATUS, holds, number, seconds, stopped, valueWords } from "./spatial_words.js";
import { entityId, parseId, pointId } from "./spatial_ids.js";

const COUNTED = { individual: "One individual", aggregate: "An aggregate of many", context: "Context" };
const POINTS_LISTED = 60; // the points of a curve its panel lists at most; the rest are counted

/** A part chosen in the view: of one arm, named by the page's id. */
class Picked {
  constructor(view, arm, id) {
    this.view = view;
    this.arm = arm;
    this.run = arm.run;
    this.id = id;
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

  describe() {
    const { run, entity } = this, id = entity.id;
    const { time, side } = this.view.readAt(this.arm);
    const shapes = [...run.shapes.values()].filter((shape) => shape.entity_id === id);
    const tracks = [...run.tracks.values()].filter((track) => track.entities.includes(id));
    const drawn = shapes.length ? shapes.map((shape) => `${shape.kind}${shape.origin?.kind === "illustrative" ? " (an illustration)" : ""}`).join(", ") : "Not drawn";
    const facts = [
      ...this.head(time, side),
      ["Kind", entity.type],
      ["Counted as", COUNTED[entity.instance_kind]],
      ["Drawn as", drawn],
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
    const plain = shapes.some((shape) => shape.origin?.kind === "illustrative") ? "Its shape is an illustration: the run records its motion and its quantities, not its form." : "";
    return this.panel(entity.label, facts, plain, opens.length ? { opens } : {});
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
}
