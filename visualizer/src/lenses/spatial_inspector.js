// What the spatial replay's view says of a part chosen in it (src/lenses/spatial.js; docs/spatial_replay_v2/
// SPECIFICATION.md, section 13.5): the panel's words, at the playhead and in the run's own words, and the list of the
// parts the page's index gives.
//
// What can be chosen is a Picked: an entity of a run (PickedEntity), one point of a curve, by its own id (PickedPoint),
// one face of a surface that is no entity, by its epoch and its place (PickedFace), or a place of a field given by a rule,
// pressed on its slice or its level surface (PickedField: a probe, whose value is the reader's), named as
// src/lenses/spatial_ids.js says. Each says the run and the run's time first, and the run's own declarations of detail last; each says what it is
// in between. Each says where the run records it at a time (`place`), from the reader's 64-bit numbers and never from
// the picture, and the inspector measures between two; a face has no one recorded place, and is not measured.

import { apply } from "../spatial/math.js";
import { DETAIL, STATUS, holds, memberWords, number, originWords, positiveWords, seconds, stopped, valueWords } from "./spatial_words.js";
import { junctionIndex, sharedEdges } from "./spatial_junctions.js";
import { entityId, faceId, parseId, pointId } from "./spatial_ids.js";
import { ruleOrigin, ruleWords } from "./spatial_field.js";

const COUNTED = { individual: "One individual", aggregate: "An aggregate of many", context: "Context" };
const POINTS_LISTED = 60; // the points of a curve, or the faces of a surface, its panel lists at most; the rest are counted
const LISTED = 300; // the parts of a run the page's list shows before a name is typed (src/ui/index.js, a section's limit)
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

/** The declaration of a surface's domain in a run (its epochs, as the view gives them), or null. */
const surfaceOf = (run, domainId) => (run.view.domains ?? []).find((item) => item.domain_id === domainId && item.kind === "surface") ?? null;

/** The entities each surface shape of a run has as its faces in some epoch (a sheet's cells), by shape: found once for each run. */
const FACES = new WeakMap();
function facesOfShapes(run) {
  let found = FACES.get(run);
  if (!found) {
    found = new Map();
    for (const shape of run.shapes.values()) if (shape.domain_id) found.set(shape, new Set((surfaceOf(run, shape.domain_id)?.epochs ?? []).flatMap((epoch) => epoch.face_entity_ids ?? [])));
    FACES.set(run, found);
  }
  return found;
}

/** The surface shapes of a run whose faces are this entity in some epoch: a cell of a sheet is drawn as a face of it. */
const sheetsOf = (run, entityId) => [...facesOfShapes(run)].filter(([, cells]) => cells.has(entityId)).map(([shape]) => shape);

/**
 * Each entity's tracks, in the run's order, with its place in each track's list, and its shapes, by its id: found once
 * for each run in one pass over the tracks' lists and the shapes, so that a part's panel reads its own (and the reader
 * is given its place) without a scan of every track's list for each part.
 */
const PARTS = new WeakMap();
const NO_PARTS = Object.freeze({ tracks: Object.freeze([]), places: Object.freeze([]), shapes: Object.freeze([]) });
function partsOf(run, entityId) {
  let found = PARTS.get(run);
  if (!found) {
    found = new Map();
    const of = (id) => found.get(id) ?? found.set(id, { tracks: [], places: [], shapes: [] }).get(id);
    for (const track of run.tracks.values()) {
      (track.entities ?? []).forEach((id, place) => {
        const part = of(id);
        if (part.tracks.at(-1) === track) return; // an entity a list names twice is one of its parts once
        part.tracks.push(track);
        part.places.push(place);
      });
    }
    for (const shape of run.shapes.values()) of(shape.entity_id).shapes.push(shape);
    PARTS.set(run, found);
  }
  return found.get(entityId) ?? NO_PARTS;
}

/**
 * Where a junction with no shape of its own is drawn at a time: { sheet }, the surface shape on whose edge between its
 * two cells it is drawn (spatial_junctions.js), or { why } it is drawn nowhere: an end with no shape, two ends that are no
 * cells of one sheet, or two cells that share no edge then. While the sheet then is being read, it is taken as drawn.
 */
function edgeOf(run, junction, time, side) {
  const name = (end) => run.entities.get(end)?.label ?? end;
  const sheet = [...facesOfShapes(run)].find(([, cells]) => cells.has(junction.from) && cells.has(junction.to))?.[0];
  if (!sheet) {
    const shaped = junctionIndex(run).shaped, bare = [junction.from, junction.to].find((end) => !shaped.has(end) && !sheetsOf(run, end).length);
    return { why: bare ? `its end ${name(bare)} has no shape` : "its two ends are no cells of one sheet" };
  }
  const surface = run.surface(sheet.domain_id, time, side);
  if (!surface.faceOffsets) return { sheet };
  return sharedEdges(surface, junction).length ? { sheet } : { why: "its two cells share no edge at this time" };
}

/** The tracks of a run on one surface's faces (`axis` "face") or vertices ("vertex"). */
const onSurface = (run, domainId, axis) => [...run.tracks.values()].filter((track) => track.kind === "quantity" && track.domain?.id === domainId && track.axis === axis);

/**
 * One element's value of a quantity on a surface, as the reader gives it (RunView.onSurface), in words; null where it
 * has none. A quantity's members are named by their labels, `chosen` (a member's id) first, a long list cut
 * (memberWords); `whole`, where given, is told every member's words of a list cut short.
 */
function elementWords(found, k, track, chosen = null, whole = null) {
  if (!found.values || k < 0 || k >= found.count || found.valid[k] === 0) return null;
  const unit = track.unit && track.unit !== "1" ? ` ${track.unit}` : "";
  if (track.members) {
    const words = memberWords(track, found.values, k * found.width, chosen);
    if (words.cut) whole?.(words.lines());
    return words.text;
  }
  if (found.width > 1) return `(${Array.from(found.values.subarray(k * found.width, (k + 1) * found.width), number).join(", ")})${unit}`;
  const value = found.values[k];
  return found.categories ? (found.categories[String(value)] ?? `Category ${value}`) : `${number(value)}${unit}`;
}

/** Each kind of shape, as the panel names it in a sentence. */
const KIND_WORDS = { sphere: "a sphere", capsule: "a capsule", marker: "a marker", heading_glyph: "a heading", axes: "frame axes", polyline: "a polyline", tube: "a tube", surface: "a surface", ellipsoid: "an ellipsoid", cylinder: "a cylinder", ring: "a ring", cone: "a cone", box: "a box", helix: "a helix", segment: "a segment" };
const kindWords = (kind) => KIND_WORDS[kind] ?? `a ${kind}`;
/** A list in words: "a, b and c". */
const listed = (items) => (items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`);
const capital = (text) => text.charAt(0).toUpperCase() + text.slice(1);
const isDrawn = (shape) => shape.origin?.kind === "illustrative";

/**
 * What a run records of a shape drawn as an illustration, in words: each of the run's own tracks that places or moves
 * it, through its own place, its heading, its points or its vertices, and every frame from its own to the world. A
 * track drawn for context is no record. Also each frame on the way that does not move and is drawn for context, and each
 * that moves by a record and stands where it is drawn for context: { recorded, drawn }.
 */
function recordedOf(run, shape) {
  const recorded = [], drawn = [], own = (id) => {
    const track = id ? run.tracks.get(id) : null;
    return track && track.declared.origin.kind !== "illustrative" ? track : null;
  };
  const place = own(shape.position_track_id), heading = own(shape.direction_track_id), points = own(shape.curve_track_id);
  const vertices = shape.domain_id ? [...run.tracks.values()].find((track) => track.kind === "surface" && track.domain?.id === shape.domain_id && track.declared.origin.kind !== "illustrative") : null;
  if (place) recorded.push(`{its} place, the track “${place.label}”`);
  if (heading) recorded.push(`which way {it} points, the track “${heading.label}”`);
  if (points) recorded.push(`{its} points, the track “${points.label}”`);
  if (vertices) recorded.push(`{its} vertices, the track “${vertices.label}”`);
  for (let id = shape.frame_id, steps = 0; id && id !== "world" && steps < 64; steps += 1) {
    const frame = run.frames.get(id)?.frame;
    if (!frame) break;
    const driver = own(frame.pose_track_id ?? frame.phase_attachment?.track_id);
    if (driver) recorded.push(`${frame.pose_track_id ? "the pose" : "the angle"} of the frame “${id}”, the track “${driver.label}”`);
    if (frame.origin?.kind === "illustrative") drawn.push(driver ? `where the frame “${id}” stands, and what it turns about, are drawn for context` : `the frame “${id}” is drawn for context`);
    id = frame.parent_frame_id;
  }
  return { recorded, drawn };
}

/**
 * The panel's words for an entity's shapes drawn as illustrations (the lead's guardrail of 1 December 2026, SHAPES.md):
 * that each is an illustration, that a helix is no recorded curve, and what of it the run records, naming each track; or
 * that it records nothing of it. One fact for each set of shapes of which the same is recorded.
 */
function illustrationFacts(run, shapes) {
  const groups = new Map();
  for (const shape of shapes.filter(isDrawn)) {
    const said = recordedOf(run, shape), key = `${said.recorded.join("|")}#${said.drawn.join("|")}`;
    if (!groups.has(key)) groups.set(key, { said, shapes: [] });
    groups.get(key).shapes.push(shape);
  }
  return [...groups.values()].map(({ said, shapes: some }) => {
    const many = some.length > 1, its = many ? "their" : "its", it = many ? "them" : "it", helix = some.some((shape) => shape.kind === "helix");
    const names = listed([...new Set(some.map((shape) => kindWords(shape.kind)))]);
    const form = `${capital(names)}, drawn as ${many ? "illustrations" : "an illustration"}${helix ? ", never a recorded curve" : ""}: the run records nothing of ${its} form.`;
    const record = said.recorded.length ? ` Of ${it} the run records only ${listed(said.recorded).replace(/\{its\}/g, its).replace(/\{it\}/g, many ? "they" : "it")}.` : ` Nor does it record where ${many ? "they stand" : "it stands"}.`;
    const context = said.drawn.length ? ` ${capital(said.drawn.join("; "))}.` : "";
    return [`${capital(names)}: ${many ? "illustrations" : "an illustration"}`, `${form}${record}${context}`];
  });
}

/** How a reader's answer was got from what was saved, in words, or null where nothing was given. */
const gotWords = (found) => (STATUS[found.status] ? `${STATUS[found.status]}${found.sampleTime !== undefined ? `, saved at ${seconds(found.sampleTime)}` : ""}` : null);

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

  /** What every panel says first: the run, and the time it is read at. Its disclosures are begun anew with it. */
  head(time, side) {
    this.lists = [];
    return [
      ["Run", this.arm.label],
      ["Run time", `${seconds(time)}${side === "before" ? ", just before the event" : ""}`],
    ];
  }

  /** The panel the page shows (src/ui/panel.js), with the package's own words that its numbers are invented. */
  panel(label, facts, plain, more = {}) {
    const view = this.view;
    const disclosures = this.lists?.length ? { disclosures: this.lists } : {};
    return { id: this.id, label, eyebrow: view.name, kind: "part", plain: view.pkg.example ? `${view.pkg.example.says}. Nothing here is a finding.` : plain, facts, sources: [], ...disclosures, ...more };
  }

  /** The member chosen of a quantity that lists members (the lens's, its id), or null. */
  chosen(track) {
    return track.members ? (this.view.memberOf?.(track.id)?.member_id ?? null) : null;
  }

  /** A quantity's every member, where its list in a fact is cut short: a disclosure of the panel, opened to see it all. */
  keepList(track, lines) {
    (this.lists ??= []).push({ title: `${track.label}: all ${lines.length} members`, lines });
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
    const parts = partsOf(run, id), at = parts.tracks.findIndex((track) => track.kind === "position");
    this.positionTrack ??= at >= 0 ? parts.tracks[at] : null;
    this.positionPlace ??= at >= 0 ? parts.places[at] : -1;
    this.curved ??= parts.tracks.some((track) => track.kind === "curve");
    const position = this.positionTrack;
    if (position) {
      if (position.declared.origin.kind === "illustrative") return { none: `its position, “${position.label}”, is an illustration` };
      const why = illustratedFrame(run, position.frame);
      if (why) return { none: `its position is given in a frame that is no recorded place: ${why}` };
      const found = run.vector(position.id, time, side, { entity: this.positionPlace });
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
    const parts = partsOf(run, id), shapes = parts.shapes, sheets = sheetsOf(run, id), tracks = parts.tracks;
    // A junction (junctions@1): its two ends by name, and where it is drawn, on the edge its two cells share where it has
    // no shape of its own (spatial_junctions.js), or why it is not; what a positive value of each directed quantity means.
    const junction = run.junction?.(id) ?? null, name = (end) => run.entities.get(end)?.label ?? end;
    const edge = junction && !shapes.length ? edgeOf(run, junction, time, side) : null;
    const named = [...shapes.map((shape) => `${shape.kind}${shape.origin?.kind === "illustrative" ? " (an illustration)" : ""}`), ...sheets.map((shape) => `a face of the surface of ${run.entities.get(shape.entity_id)?.label ?? shape.entity_id}${shape.origin?.kind === "illustrative" ? " (an illustration)" : ""}`)];
    if (edge?.sheet) named.push(`a band on the edge between ${name(junction.from)} and ${name(junction.to)}, a form of the picture's own`);
    const drawn = named.length ? named.join(", ") : `Not drawn: ${edge?.why ?? "the run gives it no shape"}`;
    const ends = junction ? [["Its first end", name(junction.from)], ["Its second end", name(junction.to)]] : [];
    const signs = junction ? tracks.filter((track) => track.directed).map((track) => [`${track.label}, counted positive`, positiveWords(track.directed, name(junction.from), name(junction.to))]) : [];
    // Where one of the viewer's body models draws this entity in place of its shapes, the panel says so (spatial_body.js).
    const model = this.view.bodies?.wordsOf(this.arm, id, drawn) ?? null;
    const facts = [
      ...this.head(time, side),
      ["Kind", entity.type],
      ["Counted as", COUNTED[entity.instance_kind]],
      ...ends,
      ["Drawn as", model ? model.drawn : drawn],
      // Each shape that is an illustration, said plainly, with what of it the run records.
      ...illustrationFacts(run, shapes),
      ...signs,
      // Its values: a quantity's members by their labels, the one chosen first, and a long list whole in a disclosure.
      // The reader is given its place in each track's list (partsOf), not its id to look for.
      ...tracks.map((track, k) => {
        const said = valueWords(run, track, time, side, parts.places[k], this.chosen(track));
        if (said.cut) this.keepList(track, said.lines());
        return [track.label, `${said.text} · ${track.declared.origin.kind}`];
      }),
      // A part no shape draws (a bath held at its value, a node that fills and empties) says what each of its quantities
      // is, in the run's own words, and where it comes from (ORIGIN_WORDS).
      ...(!named.length && tracks.some((track) => track.kind === "quantity") ? [["Where its values come from", tracks.filter((track) => track.kind === "quantity").map(originWords).join(" ")]] : []),
    ];
    // A value recorded at each point of this entity's curve, point by point, by the points' own ids.
    for (const track of tracks.filter((item) => holds(item) === "along")) {
      const along = run.along(track.id, time, side);
      if (!along.values) continue;
      const listed = (value) => (track.members ? memberWords(track, value, 0, this.chosen(track)).text : `(${value.map(number).join(", ")})`);
      const shown = along.ids.slice(0, 12).map((point, k) => `${point}: ${along.values[k] === null ? "missing" : (along.labels?.[k] ?? (Array.isArray(along.values[k]) ? listed(along.values[k]) : number(along.values[k])))}`);
      facts.push([`${track.label}, point by point`, `${shown.join(" · ")}${along.ids.length > 12 ? ` · and ${along.ids.length - 12} more` : ""}`]);
    }
    facts.push(...this.life(id, time, side));
    const frame = entity.frame_id ? run.frames.get(entity.frame_id)?.frame : null;
    if (frame?.phase_attachment) {
      const words = run.tracks.get(frame.phase_attachment.track_id)?.declared.direction_words;
      if (words) facts.push(["A positive angle turns", `${words.positive}, seen from ${words.seen_from}`]);
      if (frame.origin?.says) facts.push(["Where it is drawn", frame.origin.says]);
    }
    facts.push(...this.detailFacts(id, tracks, [...shapes, ...sheets]));
    // A curve's points, each to be chosen by its own id, and a surface's faces, each by its epoch and its place (a sheet's
    // by its entity): those of the epoch the time lies in.
    const opens = [];
    // A junction's two ends, each to be chosen; and an end's junctions, each with the part at its other end.
    if (junction) opens.push({ title: "Its two ends", items: [junction.from, junction.to].map((end) => ({ id: entityId(run.id, end), label: name(end) })), count: null });
    const joined = junctionIndex(run).ends.get(id) ?? [];
    if (joined.length) opens.push({ title: "Its junctions", items: joined.map(({ junction: item, other }) => ({ id: entityId(run.id, item.id), label: `${name(item.id)}, with ${name(other)}` })), count: joined.length });
    for (const shape of shapes.filter((item) => item.domain_id)) {
      const surface = run.surface(shape.domain_id, time, side);
      if (!surface.faceCount) continue;
      const listed = Math.min(POINTS_LISTED, surface.faceCount), cells = surface.faceEntityIds;
      const items = Array.from({ length: listed }, (_, f) => (cells ? { id: entityId(run.id, cells[f]), label: run.entities.get(cells[f])?.label ?? cells[f] } : { id: faceId(run.id, shape.domain_id, surface.epoch, f), label: `Face ${f + 1}${surface.faceIds ? ` (${surface.faceIds[f]})` : ""}` }));
      opens.push({ title: `${listed < surface.faceCount ? `The first ${listed} of its faces` : "Its faces"} at this time (its epoch ${surface.epoch})`, items, count: surface.faceCount });
    }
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
        const text = value === null || value === undefined ? "No value" : item.kind === "material_frames" ? `(${value.map(number).join(", ")}) as x, y, z, w` : found.labels?.[at] ?? (item.members ? memberWords(item, value, 0, this.chosen(item)).text : Array.isArray(value) ? `(${value.map(number).join(", ")})${itemUnit}` : `${number(value)}${itemUnit}`);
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

/**
 * One face of a surface that is no entity, by the epoch it is a face of and its place among that epoch's faces: the
 * values recorded on it and at its corners, where the time's epoch is its own.
 */
class PickedFace extends Picked {
  constructor(view, arm, id, shape, domain, epoch, place) {
    super(view, arm, id);
    this.shape = shape; // the surface shape that draws it
    this.domain = domain; // its domain's declaration
    this.epoch = epoch; // its epoch's declaration
    this.face = place;
    this.entity = arm.run.entities.get(domain.entity_id);
  }

  get label() {
    return `Face ${this.face + 1} of ${this.entity.label}`;
  }

  /** A face has no one recorded place to measure from: its corners have theirs. */
  place() {
    return { none: "a face has no one recorded place: its corners have theirs" };
  }

  describe() {
    const { run, domain, epoch, face, entity, shape } = this;
    const { time, side } = this.view.readAt(this.arm);
    const domainId = domain.domain_id, facts = [...this.head(time, side), ["On the surface", `${entity.label} (${domainId})`]];
    const onFaces = onSurface(run, domainId, "face"), onVertices = onSurface(run, domainId, "vertex");
    const now = run.epoch(domainId, time, side), surface = run.surface(domainId, time, side);
    if (now?.epoch_id !== epoch.epoch_id) facts.push(["Its place", now ? `Not a face of the surface at this time: its faces then are those of its epoch ${now.epoch_id}.` : "Not a face of the surface at this time: it has no epoch then."]);
    else if (surface.status === "loading") facts.push(["Its place", "Being read"]);
    else if (!surface.faceOffsets) facts.push(["Its place", `No value: ${stopped(surface.reason || "nothing was recorded at this time")}`]);
    else {
      const start = surface.faceOffsets[face], end = surface.faceOffsets[face + 1], corners = Array.from(surface.faceVertices.subarray(start, end));
      facts.push(["Its epoch", `${epoch.epoch_id}, face ${face + 1} of ${surface.faceCount}`]);
      if (surface.faceIds) facts.push(["Its id", String(surface.faceIds[face])]);
      facts.push(["Its vertices", String(corners.length)]);
      // A corner the run does not give at this time: the face is not drawn then.
      if (surface.valid && corners.some((v) => !surface.valid[v])) facts.push(["Its corners", "Not all given at this time: the face is not drawn."]);
      const got = [];
      if (surface.status !== "static" && gotWords(surface)) got.push([run.tracks.get(surface.track)?.label ?? "Its corners", gotWords(surface)]);
      for (const track of onFaces) {
        const found = run.onSurface(track.id, time, side), mine = found.epoch === epoch.epoch_id ? found : {};
        facts.push([track.label, `${elementWords(mine, face, track, this.chosen(track), (lines) => this.keepList(track, lines)) ?? "No value"} · ${track.declared.origin.kind}`]);
        if (gotWords(found)) got.push([track.label, gotWords(found)]);
      }
      for (const track of onVertices) {
        const found = run.onSurface(track.id, time, side), mine = found.epoch === epoch.epoch_id ? found : {};
        const words = corners.map((v) => `${surface.vertexIds ? surface.vertexIds[v] : `vertex ${v + 1}`}: ${elementWords(mine, v, track, this.chosen(track)) ?? "no value"}`);
        facts.push([`${track.label}, at its corners`, `${words.join(" · ")} · ${track.declared.origin.kind}`]);
        if (gotWords(found)) got.push([track.label, gotWords(found)]);
      }
      // How its values were got from what was saved (section 13.5): once where all were got alike.
      if (got.length) facts.push(["How its values were got", got.every(([, words]) => words === got[0][1]) ? got[0][1] : got.map(([label, words]) => `${label}: ${words}`).join("; ")]);
    }
    facts.push(...this.life(entity.id, time, side));
    facts.push(...this.detailFacts(entity.id, [...onFaces, ...onVertices, ...(run.tracks.get(surface.track) ? [run.tracks.get(surface.track)] : [])], [shape]));
    const opens = [{ title: "The surface it lies on", items: [{ id: entityId(run.id, entity.id), label: entity.label }], count: null }];
    const plain = shape.origin?.kind === "illustrative" ? "A face of a surface drawn for context: the run records the values on it, not its form." : "A face of a recorded surface, by its epoch and its place: its corners and its values are the run's.";
    return this.panel(`Face ${face + 1}`, facts, plain, { opens });
  }
}

/**
 * A place of a field given by a rule, pressed on its slice or its level surface (spatial_field.js): a probe. Its value
 * is the reader's own (`run.field`) at that place, in the field's frame, at the playhead, never the picture's colour.
 */
class PickedField extends Picked {
  constructor(view, arm, id, field, at) {
    super(view, arm, id);
    this.field = field;
    this.at = at; // the place probed, in the field's frame, as the id gives it (64 bits)
  }

  get label() {
    return `${this.field.label} at ${placeWords(this.at)} ${this.run.view.coordinates.length_unit}`;
  }

  /** The place probed, in the world, where the field's frame has a place then: a place to measure from. */
  place(time, side) {
    const found = inWorld(this.run, this.field.frame_id, this.at, time, side);
    return found.none ? found : { at: found.at, what: `the place probed of ${this.field.label}` };
  }

  describe() {
    const { run, field, at } = this, { time, side } = this.view.readAt(this.arm), length = run.view.coordinates.length_unit, unit = field.quantity?.unit ?? "1";
    const found = run.field(field.field_id, at, time, side), epoch = found.epoch_id ? field.epochs.find((item) => item.epoch_id === found.epoch_id) : null;
    const facts = [...this.head(time, side), ["The field", `${field.label} (${field.field_id})`]];
    if (found.status === "stated") facts.push(["Its value", `${number(found.value)}${unit !== "1" ? ` ${unit}` : ""} (as read, in full: ${String(found.value)})`]);
    else facts.push(["Its value", `No value: ${stopped(found.reason)} The reader's reason: ${found.why}.`]);
    facts.push(["The place", `${placeWords(at)} ${length}, in the field's frame (${field.frame_id === "world" ? "the world's" : `“${field.frame_id}”`})`]);
    if (epoch) facts.push(["Its epoch", `${epoch.epoch_id}, ${epoch.rule ? ruleWords(epoch.rule, unit, length) : "given on a grid"}`]);
    if (epoch?.rule) facts.push(["Its form", epoch.rule.form]);
    if (found.origin ?? epoch?.rule?.origin) facts.push(["Its origin", ruleOrigin(found.origin ?? epoch.rule.origin)]);
    facts.push(["How it was got", "The reader's own call, in 64 bits, at the place pressed and the time shown: the rule's value there, as the run states it. The picture's colours are worked out by the graphics card in 32 bits."]);
    return this.panel(field.label, facts, "A place of a field the run gives by a rule: its value is the rule's own there, at the time shown.");
  }
}

/** Three numbers of a place, in words. */
const placeWords = (at) => `(${at.map(number).join(", ")})`;

export class SpatialInspector {
  /** `view` is the lens: its arms, its `readAt(arm)`, its package (`pkg`) and its name (`name`), read as they are. */
  constructor(view) {
    this.view = view;
  }

  /**
   * What an id names among the arms shown, as a Picked, or null. A point is named by its curve's track and its id, a face
   * by its surface, its epoch and its place, at any time.
   */
  find(id) {
    const named = parseId(id);
    const arm = named ? this.view.arms.find((item) => item.run.id === named.runId) : null;
    if (!arm) return null;
    if (named.fieldId !== undefined) {
      // A place of a field, at any time: a field the run states.
      const field = arm.run.fields?.get(named.fieldId);
      return field ? new PickedField(this.view, arm, id, field, named.at) : null;
    }
    if (named.domainId !== undefined) {
      // A face, at any time: a face of an epoch of a surface the run draws.
      const domain = surfaceOf(arm.run, named.domainId), epoch = domain?.epochs.find((item) => item.epoch_id === named.epochId);
      const shape = [...arm.run.shapes.values()].find((item) => item.domain_id === named.domainId);
      return epoch && shape && named.place < epoch.face_count ? new PickedFace(this.view, arm, id, shape, domain, epoch, named.place) : null;
    }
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

  /**
   * The parts of each arm, for the page's index: an arm's label over its parts where two are shown. Each part is listed
   * by its id and its label, which is all the list reads (src/ui/index.js); its panel is made when it is chosen. A run of
   * many parts (a sheet of thousands of cells) has its first LISTED shown, and typing searches all of them.
   */
  sections() {
    const view = this.view;
    return view.arms.map((arm) => ({ label: view.arms.length > 1 ? arm.label : "Parts", limit: LISTED, entities: Array.from(arm.run.entities.values(), (entity) => ({ id: entityId(arm.run.id, entity.id), label: entity.label, kind: "part" })) }));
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
