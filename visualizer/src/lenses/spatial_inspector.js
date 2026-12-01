// What the spatial replay's view says of a part chosen in it (src/lenses/spatial.js; docs/spatial_replay_v2/
// SPECIFICATION.md, section 13.5): the panel's words for an entity of a run shown, at the playhead, in the run's own
// words, and the list of the parts the page's index gives.
//
// A part is named by an id of the page's: `spatial:<run>:<entity>`. Run ids are ids (no colon) and come first, so that an
// entity's id, which may be any words, is the id's tail.

import { DETAIL, holds, number, seconds, stopped, valueWords } from "./spatial_words.js";

/** A part's id read: { runId, entityId }, or null where it is not one of this view's. */
export function parseId(id) {
  const [, runId, entityId] = /^spatial:([^:]+):(.+)$/.exec(id || "") || [];
  return runId ? { runId, entityId } : null;
}

export class SpatialInspector {
  /** `view` is the lens: its arms, its playhead (`player`), its package (`pkg`) and its name (`name`), read as they are. */
  constructor(view) {
    this.view = view;
  }

  /** The arm a part's id names, with its run and its entity, or null where no arm shown has it. */
  find(id) {
    const named = parseId(id);
    const arm = named ? this.view.arms.find((item) => item.run.id === named.runId) : null;
    const entity = arm?.run.entities.get(named.entityId);
    return entity ? { arm, run: arm.run, entity, entityId: named.entityId } : null;
  }

  has(id) {
    return Boolean(this.find(id));
  }

  /** The parts of each arm, for the page's index: an arm's label over its parts where two are shown. */
  sections() {
    const view = this.view;
    return view.arms.map((arm) => ({ label: view.arms.length > 1 ? arm.label : "Parts", entities: [...arm.run.entities.values()].map((entity) => this.describe(`spatial:${arm.run.id}:${entity.id}`)).filter(Boolean) }));
  }

  describe(id) {
    const found = this.find(id);
    if (!found) return null;
    const view = this.view, { arm, run, entity, entityId } = found;
    const { time, side } = view.readAt(arm);
    const shapes = [...run.shapes.values()].filter((shape) => shape.entity_id === entityId);
    const tracks = [...run.tracks.values()].filter((track) => track.entities.includes(entityId));
    const drawn = shapes.length ? shapes.map((shape) => `${shape.kind}${shape.origin?.kind === "illustrative" ? " (an illustration)" : ""}`).join(", ") : "Not drawn";
    const facts = [
      ["Run", arm.label],
      ["Run time", `${seconds(time)}${side === "before" ? ", just before the event" : ""}`],
      ["Kind", entity.type],
      ["Counted as", { individual: "One individual", aggregate: "An aggregate of many", context: "Context" }[entity.instance_kind]],
      ["Drawn as", drawn],
      ...tracks.map((track) => [track.label, `${valueWords(run, track, time, side, entityId).text} · ${track.declared.origin.kind}`]),
    ];
    // A value recorded at each point of this entity's curve, point by point, by the points' own ids.
    for (const track of tracks.filter((item) => holds(item) === "along")) {
      const along = run.along(track.id, time, side);
      if (!along.values) continue;
      const shown = along.ids.slice(0, 12).map((point, k) => `${point}: ${along.values[k] === null ? "missing" : (along.labels?.[k] ?? (Array.isArray(along.values[k]) ? `(${along.values[k].map(number).join(", ")})` : number(along.values[k])))}`);
      facts.push([`${track.label}, point by point`, `${shown.join(" · ")}${along.ids.length > 12 ? ` · and ${along.ids.length - 12} more` : ""}`]);
    }
    const life = entity.lifetime;
    if (life.birth_s !== null || life.death_s !== null) facts.push(["Its life in the run", `${life.birth_s === null ? "From the start" : `From ${seconds(life.birth_s)}`} ${life.death_s === null ? "to the end" : `until ${seconds(life.death_s)}`} · ${run.alive(entityId, time, side) ? "alive at the time shown" : "not alive at the time shown"}`]);
    const frame = entity.frame_id ? run.frames.get(entity.frame_id)?.frame : null;
    if (frame?.phase_attachment) {
      const words = run.tracks.get(frame.phase_attachment.track_id)?.declared.direction_words;
      if (words) facts.push(["A positive angle turns", `${words.positive}, seen from ${words.seen_from}`]);
      if (frame.origin?.says) facts.push(["Where it is drawn", frame.origin.says]);
    }
    facts.push(...this.detailFacts(run, entityId, tracks, shapes));
    return {
      id,
      label: entity.label,
      eyebrow: view.name,
      kind: "part",
      plain: view.pkg.example ? `${view.pkg.example.says}. Nothing here is a finding.` : shapes.some((shape) => shape.origin?.kind === "illustrative") ? "Its shape is an illustration: the run records its motion and its quantities, not its form." : "",
      facts,
      sources: [],
    };
  }

  /**
   * What the run declares of its own detail for one entity (section 10.3): the entries that speak of the whole run, of
   * this entity, of one of its tracks or of one of its shapes, in the run's own words. Nothing is added to them but
   * the fields a reader should not miss: the model, what it holds for, the precision, and what is context only.
   */
  detailFacts(run, entityId, tracks, shapes) {
    const detail = run.view.detail ?? {};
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
