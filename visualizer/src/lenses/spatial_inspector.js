// What the spatial replay's view says of a part chosen in it (src/lenses/spatial.js; docs/spatial_replay_v2/
// SPECIFICATION.md, section 13.5): the panel's words, at the playhead and in the run's own words, and the list of the
// parts the page's index gives.
//
// Each part's card leads with how it is modelled, as the run says it (spatial_modelled.js: every field of each physical
// approximation that applies to it, with the pieces that compute it resolved in the viewer's own Laws library, its
// numbers as it ran and what it reads and sets; or that the package states nothing of it), an illustration said before
// anything else; then how it was recorded and how it is drawn, its state at the time shown, and what of it is drawn for
// context. An entry of the run's physical approximations has a card of its own (PickedEntry), side by side in two runs,
// as the reader pairs them where the two are a comparison of the kind `models`. The values on the picture of what an
// entry reads and sets follow the playhead (`readoutLive`, from the card's readout). A part a body model's `turning` port
// binds says its state at the time shown, which follows the playhead too, and what the picture draws at its foot (the
// viewer's own illustration of the organism's machine, said so), with a door to the viewer's Machines side (`turningOf`).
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
import { ordinal } from "./spatial_field_grid.js";
import { aliveCount, isMemberOf, lifeOf, livingAt, memberName, numberOf, rowOf } from "./spatial_population.js";
import { faceIdOf, junctionsOf, shareEdge, sheetsOfPopulation } from "./spatial_sheet.js";
import { sourceOf } from "./spatial_path.js";
import { appliesWords, entryCardId, entryLead, fieldsOf, libraryOf, machineDoor, markedBy, leadOf, motorOf, nameOf, pairingOf, parseEntryId, partOf, sidesOf, sourceWords, statedOf, turningStateOf } from "./spatial_modelled.js";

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
    // While the run's whole check runs, or once it refused the run (spatial_checks.js): never said sound before it ends.
    const check = this.view.checks?.fact?.(this.run) ?? null;
    return [
      ["Run", this.arm.label],
      ["Run time", `${seconds(time)}${side === "before" ? ", just before the event" : ""}`],
      ...(check ? [check] : []),
    ];
  }

  /** The panel the page shows (src/ui/panel.js), with the package's own words that its numbers are invented. */
  panel(label, facts, plain, more = {}) {
    const view = this.view;
    const disclosures = this.lists?.length ? { disclosures: this.lists } : {};
    const said = view.pkg.example ? `${view.pkg.example.says}. Nothing here is a finding.` : plain;
    // A lead whose illustration the panel's plain words say already does not say it again.
    const lead = more.lead ? { lead: () => more.lead(Boolean(more.modelled?.illustration) && more.modelled.illustration === said) } : {};
    return { id: this.id, label, eyebrow: view.name, kind: "part", plain: said, facts, sources: [], ...disclosures, ...more, ...lead };
  }

  /**
   * How a part is modelled (spatial_modelled.js, partOf), for its card: { modelled, stated, lead } where `modelled` is what
   * the run says in its own words (each entry that applies, or that the package states nothing), `stated` what each
   * entry's fields of step 8 give (its pieces resolved in the viewer's own library, its numbers as it ran and what it reads
   * and sets), and `lead` makes the card's own element where the page draws it. `illustration`, where the part is drawn as
   * one, is said before anything else; `more` adds the caller's own elements (a body's charts and its neighbours) under it;
   * `who` is the part as the picture of reads and sets reads its tracks ({ entity } or { member, population }); `turning`,
   * for a part a body model's `turning` port binds (turningOf), its state at the time shown and the motor at its foot.
   */
  modelledPart(entityId, tracks, shapes, label, illustration, more = () => [], who = { entity: entityId }, turning = null) {
    const view = this.view, library = libraryOf(view.pageScene), run = this.run, id = this.id, arm = this.arm;
    const { modelled, stated } = partOf(run, { entityId, trackIds: tracks.map((track) => track.id), shapeIds: shapes.map((shape) => shape.representation_id) }, { label, illustration, library, who });
    const made = sourceWords(view.pkg?.source?.() ?? null);
    // The values that follow the playhead are collected once the card is begun anew (liveFor), and only then made.
    const lead = (said) => {
      const live = view.inspector.liveFor(id);
      return view.inspector.drawnLead(leadOf(run, id.startsWith("spatial:") ? entityId : null, said ? { ...modelled, illustration: null } : modelled, more(), { stated, library, made, live, arm, at: view.readAt(arm), turning }));
    };
    return { modelled, stated, lead, ...(turning ? { turning } : {}) };
  }

  /**
   * Where a body model draws this entity as a part its body's entry (or the viewer's convention) binds by the `turning`
   * port: { entity, state, motor, door }, its state at the time shown (turningStateOf: its angle, its state of categories,
   * each quantity placed at its motor), what the picture draws at its foot (motorOf, from the model's machine and the
   * file's parts drawn there) and the door to the viewer's Machines side (machineDoor, from the page's own catalogue);
   * null for any other entity, and where no model draws it.
   */
  turningOf(entityId) {
    const view = this.view, run = this.run, scene = view.bodies?.of?.(this.arm) ?? null;
    if (!scene?.binds?.(entityId)) return null;
    const binding = (view.bodies.bindingsOf?.(run)?.bodies ?? []).find((one) => one.turning.some((part) => part.entity === entityId));
    const part = binding?.turning.find((one) => one.entity === entityId);
    if (!part) return null;
    const model = scene.model, machine = model?.machine ?? null, state = turningStateOf(run, part, binding.places);
    // Where its thread is drawn in its forms (section 19.6): its motor's turning as read from its recorded angle (the run's),
    // and what its thread is drawn as (the picture's own), each said again as the playhead moves.
    const p = scene.partIndex?.get(entityId);
    if (model?.filament && p !== undefined && scene.motorWordsAt) {
      state.push({ role: "sense", id: part.phase, place: null, label: "the run's", words: "Its motor, read from its recorded angle", read: (time, side) => scene.motorWordsAt(p, time, side) });
      state.push({ role: "form", id: "", place: null, label: "the picture's own", words: "Its thread", read: (time, side) => scene.threadWordsAt(p, time, side) });
    }
    return { entity: entityId, state, motor: motorOf(machine, machine?.drawn ? (model.motorParts?.(entityId) ?? null) : null), door: machineDoor(view.pageScene?.catalogue ?? null, machine) };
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
   * What the run declares of how one entity was recorded and how it is drawn (section 10.3): the entries that speak of
   * the whole run, of this entity, of one of its tracks or of one of its shapes, in the run's own words, with the fields a
   * reader should not miss: the precision, and what is context only. How it is modelled leads the card (`modelled`).
   */
  detailFacts(entityId, tracks, shapes) {
    const detail = this.run.view.detail ?? {};
    const named = (list, ids) => Array.isArray(list) && list.some((id) => ids.includes(id));
    const trackIds = tracks.map((track) => track.id), shapeIds = shapes.map((shape) => shape.representation_id);
    const applies = (entry) => entry.applies_to === "run" || named(entry.applies_to?.entities, [entityId]) || named(entry.applies_to?.tracks, trackIds) || named(entry.applies_to?.representations, shapeIds);
    const words = (entry) =>
      [stopped(entry.says), entry.model ? stopped(`Model: ${entry.model}`) : "", entry.validity ? stopped(`It holds for: ${entry.validity}`) : "", entry.precision ? stopped(`Precision: ${entry.precision}`) : "", entry.stage === "packaging" ? "Made when the package was packed, not by the run." : "", entry.context_only ? "Shown for context only." : ""].filter(Boolean).join(" ");
    return DETAIL.filter(([key]) => key !== "physical_approximation").flatMap(([key, label]) => {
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
    // A population's own entity (populations@1): the bodies as a whole, drawn as each of its members by its shapes; an
    // entity may be several populations' (a large sheet's junctions, three tables of one sheet's).
    const populations = [...(run.populations?.values() ?? [])].filter((item) => item.checked?.data?.entity_id === id);
    const crowd = [...run.shapes.values()].filter((shape) => populations.some((population) => shape.population_id === population.id));
    if (crowd.length) named.push(`each of its members, ${crowd.map((shape) => `${shape.kind}${shape.origin?.kind === "illustrative" ? " (an illustration)" : ""}`).join(", ")}`);
    const joining = populations.filter((item) => item.joins);
    if (joining.length) named.push(`its junctions${populations.length > 1 ? ` (${joining.map((item) => item.id).join(", ")})` : ""}, each as a band on the edge its two cells share, or as its seam where the run states one`);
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
      // How it was recorded and how it is drawn, as the run declares them (section 10.3).
      ...this.detailFacts(id, tracks, [...shapes, ...sheets]),
      ["Drawn as", model ? model.drawn : drawn],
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
    // Its members at the time shown: how many its table in force gives alive, worked out by the viewer from the run's
    // saved lives only (the run's own count, where it records one, is one of its quantities above); each a press away.
    const tables = populations.map((population) => ({ population, members: run.population(population.id, time, side) }));
    for (const { population, members } of tables) {
      const of = populations.length > 1 ? ` (the population “${population.id}”)` : "";
      facts.push([`Each member is${of}`, `${population.of.label} and its number (${population.of.type})`]);
      if (members.status === "read") facts.push([`Its members at the time shown${of}`, `${aliveCount(members, time, side).toLocaleString("en-US")} alive, of the ${members.count.toLocaleString("en-US")} its table of the epoch ${members.epoch} lists: worked out by the viewer from the run's saved lives only, of the members the run saved`]);
      else facts.push([`Its members at the time shown${of}`, members.status === "loading" ? "Being read" : `No table: ${stopped(members.reason ?? "")}`]);
    }
    const frame = entity.frame_id ? run.frames.get(entity.frame_id)?.frame : null;
    if (frame?.phase_attachment) {
      const words = run.tracks.get(frame.phase_attachment.track_id)?.declared.direction_words;
      if (words) facts.push(["A positive angle turns", `${words.positive}, seen from ${words.seen_from}`]);
      if (frame.origin?.says) facts.push(["Where it is drawn", frame.origin.says]);
    }
    // What of it is drawn for context: each shape that is an illustration, said plainly, with what of it the run records.
    facts.push(...illustrationFacts(run, shapes));
    // A curve's points, each to be chosen by its own id, and a surface's faces, each by its epoch and its place (a sheet's
    // by its entity): those of the epoch the time lies in.
    const opens = [];
    // A junction's two ends, each to be chosen; and an end's junctions, each with the part at its other end.
    if (junction) opens.push({ title: "Its two ends", items: [junction.from, junction.to].map((end) => ({ id: entityId(run.id, end), label: name(end) })), count: null });
    // A population's members alive at the time, the first POINTS_LISTED, each a press away: found by number otherwise.
    for (const { population, members } of tables) {
      if (members.status !== "read") continue;
      const items = [];
      for (let k = 0; k < members.count && items.length < POINTS_LISTED; k += 1) if (livingAt(members, k, time, side)) items.push({ id: entityId(run.id, `${population.id}:${members.numbers[k]}`), label: memberName(run, population, members.numbers[k]) });
      const alive = aliveCount(members, time, side), of = populations.length > 1 ? ` (the population “${population.id}”)` : "";
      if (items.length) opens.push({ title: `${items.length < alive ? `The first ${items.length} of its members` : "Its members"}${of} alive at this time (any other is found by its number in the list of parts)`, items, count: alive });
    }
    const joined = junctionIndex(run).ends.get(id) ?? [];
    if (joined.length) opens.push({ title: "Its junctions", items: joined.map(({ junction: item, other }) => ({ id: entityId(run.id, item.id), label: `${name(item.id)}, with ${name(other)}` })), count: joined.length });
    for (const shape of shapes.filter((item) => item.domain_id)) {
      const surface = run.surface(shape.domain_id, time, side);
      if (!surface.faceCount) continue;
      const listed = Math.min(POINTS_LISTED, surface.faceCount);
      const items = Array.from({ length: listed }, (_, f) => {
        const cell = faceIdOf(surface, f); // a sheet's cell: its entity, or its member (a large sheet's)
        return cell ? { id: entityId(run.id, cell), label: partName(run, cell) } : { id: faceId(run.id, shape.domain_id, surface.epoch, f), label: `Face ${f + 1}${surface.faceIds ? ` (${surface.faceIds[f]})` : ""}` };
      });
      opens.push({ title: `${listed < surface.faceCount ? `The first ${listed} of its faces` : "Its faces"} at this time (its epoch ${surface.epoch})`, items, count: surface.faceCount });
    }
    for (const track of tracks.filter((item) => item.kind === "curve")) {
      const curve = run.curve(track.id, time, side);
      if (!curve.ids) continue;
      const listed = curve.ids.slice(0, POINTS_LISTED);
      opens.push({ title: `${listed.length < curve.ids.length ? `The first ${listed.length} of its points` : "Its points"} at this time (${track.label})`, items: listed.map((point) => ({ id: pointId(run.id, track.id, point), label: `Point ${point}` })), count: curve.ids.length });
    }
    const plain = model ? model.plain : shapes.some((shape) => shape.origin?.kind === "illustrative") ? "Its shape is an illustration: the run records its motion and its quantities, not its form." : "";
    // An illustration (a shape the run declares one, or a model of the viewer's own) is said before anything of a model.
    const illustration = model ? model.plain : plain || null;
    // A part the model draws by its `turning` port: its state at the time shown, and what the picture draws at its foot.
    const turning = model ? this.turningOf(id) : null;
    const said = this.modelledPart(id, tracks, [...shapes, ...sheets], entity.label, illustration, () => this.view.partTools?.(this.arm, id) ?? [], { entity: id }, turning);
    return this.panel(entity.label, facts, plain, { ...(opens.length ? { opens } : {}), ...(model ? { sections: model.sections } : {}), ...said });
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
    const illustration = track.declared.origin.kind === "illustrative" ? `Its curve, “${track.label}”, is an illustration: the run records nothing of its form.` : null;
    return this.panel(`Point ${point}`, facts, "A point of a recorded curve, by its own id: its place and its values are the run's.", { opens, ...this.modelledPart(entity.id, [track, ...on], shapes, `the point ${point} of ${entity.label}`, illustration) });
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
    const said = this.modelledPart(entity.id, [...onFaces, ...onVertices, ...(run.tracks.get(surface.track) ? [run.tracks.get(surface.track)] : [])], [shape], `the face ${face + 1} of ${entity.label}`, shape.origin?.kind === "illustrative" ? plain : null);
    return this.panel(`Face ${face + 1}`, facts, plain, { opens, ...said });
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
    const guest = this.view.fields?.of?.(this.arm), member = guest?.source.member ?? 0;
    const found = run.field(field.field_id, at, time, side, { level: 0, member }), epoch = found.epoch_id ? field.epochs.find((item) => item.epoch_id === found.epoch_id) : epochOfField(run, field, time, side);
    if (epoch?.grid) return this.gridPanel(found, epoch, member);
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

  /**
   * A probe of an epoch on a grid: what `run.field` answers at level 0 (the value with its unit, the cell or the node, the
   * saved time or the blend between two, the level read, the origin); while level 0's brick is on its way, the coarsest
   * level's value the reader holds, said to be that, and "being read"; or no value and the reader's reason.
   */
  gridPanel(found, epoch, member) {
    const { run, field, at } = this, { time, side } = this.view.readAt(this.arm), length = run.view.coordinates.length_unit, unit = field.quantity?.unit ?? "1", grid = epoch.grid;
    const facts = [...this.head(time, side), ["The field", `${field.label} (${field.field_id})${field.quantity?.members ? `, its member ${field.quantity.members[member]?.label ?? member}` : ""}`]];
    const units = unit !== "1" ? ` ${unit}` : "";
    // Probed only where the run's whole check has held the saved rows of the time shown (spatial_checks.js, `held`), at
    // every level: until then no value is given, the coarser levels' neither, and the card is said again as it holds more.
    const checks = this.view.checks;
    if (checks && !checks.held(run, field.field_id, time, side)) {
      facts.push(["Its value", checks.refused(run) ? "Not given: the reader's whole check refused this run, and nothing of it is drawn or probed." : "Being checked: the reader's whole check of this run has not yet held the saved row this time needs. Its value is given once it has; the picture shows the look of loading there meanwhile."]);
      facts.push(["The place", `${placeWords(at)} ${length}, in the field's frame (${field.frame_id === "world" ? "the world's" : `“${field.frame_id}”`})`]);
      facts.push(["Its epoch", `${epoch.epoch_id}, given on a grid of ${grid.shape.join(" by ")} ${grid.values_at === "cell" ? "cells" : "nodes"}${grid.values_at === "node" ? `, ${grid.between === "linear" ? "linear between them" : "known at its nodes only"}` : ""}`]);
      return this.panel(field.label, facts, "A place of a field the run gives on a grid: its value is the grid's own there, at the time shown, by the grid's and the track's rules.");
    }
    let shown = found, note = null;
    const asked = `${time}|${side}|${checks?.heldCount?.(run) ?? ""}`;
    if (found.status === "loading" && this.asked !== asked) {
      // Level 0's bricks about the place asked for once at each time (two cells or nodes each way), and again where the
      // run's check has let them go meanwhile: the panel is said again once read.
      const cell = [0, 1, 2].map((a) => Math.floor((at[a] - grid.low[a]) / grid.spacing[a]));
      this.asked = asked;
      run.prepareField(field.field_id, time, { side, level: 0, box: { low: cell.map((c) => c - 1), high: cell.map((c) => c + 2) } }).then(() => this.view.onPanel?.(), () => {});
    }
    if (found.status === "loading") {
      // Level 0 is being read: the coarsest level that holds the place now, said as the packager's mean, never the recording.
      const levels = Math.max(1, run.fieldLevels(field.field_id).length);
      for (let level = levels - 1; level > 0; level -= 1) {
        const coarse = run.field(field.field_id, at, time, side, { level, member });
        if (coarse.value !== undefined) {
          shown = coarse;
          note = `Level 0 is being read: this is the packager's level of factor ${coarse.level}, ${grid.values_at === "cell" ? "a mean over its saved cells" : "its saved nodes alone"}, never the recording`;
          break;
        }
      }
    }
    const how = { saved: `as saved at ${number(shown.sampleTime)} s`, held: `held from its saved time ${number(shown.sampleTime)} s by the track's policy`, interpolated: `blended between its saved times ${number(shown.sampleTime)} s and ${number(shown.nextTime)} s by the track's policy` }[shown.status];
    if (shown.value !== undefined) facts.push(["Its value", `${number(shown.value)}${units} (as read, in full: ${String(shown.value)})${note ? ` · ${note}` : ""}`]);
    else if (found.status === "loading") facts.push(["Its value", "Being read: the brick that holds it is on its way, and no coarser level holds it yet."]);
    else facts.push(["Its value", `No value: ${stopped(found.reason)} The reader's reason: ${found.why}.`]);
    facts.push(["The place", `${placeWords(at)} ${length}, in the field's frame (${field.frame_id === "world" ? "the world's" : `“${field.frame_id}”`})`]);
    facts.push(["Its epoch", `${epoch.epoch_id}, given on a grid of ${grid.shape.join(" by ")} ${grid.values_at === "cell" ? "cells" : "nodes"}${grid.values_at === "node" ? `, ${grid.between === "linear" ? "linear between them" : "known at its nodes only"}` : ""}`]);
    if (shown.cells?.length) facts.push([grid.values_at === "cell" ? "Its cell" : shown.cells.length > 1 ? "Its nodes" : "Its node", shown.cells.map((cell) => `(${[...cell].reverse().join(", ")})`).join(", ") + " along x, y and z"]);
    if (how) facts.push(["When", how]);
    if (shown.level !== undefined) facts.push(["The level read", shown.level === 1 ? "Level 0, the values as saved" : grid.values_at === "cell" ? `The packager's level of factor ${shown.level}: each value the mean of ${shown.level} by ${shown.level} by ${shown.level} saved cells, never the recording` : `The packager's level of factor ${shown.level}: every ${ordinal(shown.level)} saved node, never the recording between them`]);
    if (shown.origin) facts.push(["Its origin", ruleOrigin(shown.origin)]);
    facts.push(["How it was got", "The reader's own call, in 64 bits, at the place pressed and the time shown, at level 0, whichever level the picture draws. The picture's colours are worked out by the graphics card in 32 bits."]);
    return this.panel(field.label, facts, "A place of a field the run gives on a grid: its value is the grid's own there, at the time shown, by the grid's and the track's rules.");
  }
}

/** The epoch of a field that holds a time of its run, on a side (spatial_field.js, epochOf), read here where the reader names none. */
function epochOfField(run, field, time, side) {
  const inside = side === "before" ? run.start < time && time <= run.end : run.start <= time && time <= run.end;
  return inside ? (field.epochs.find((epoch) => epoch.start_s <= time && (epoch.end_s === null || time < epoch.end_s)) ?? null) : null;
}

/** Three numbers of a place, in words. */
const placeWords = (at) => `(${at.map(number).join(", ")})`;

/** The population of a run a member's id names, by its form (`<population>:<number>`, written the one way), or null. */
function populationOfMember(run, id) {
  const parts = typeof id === "string" ? id.split(":") : [];
  const population = parts.length === 2 ? run.populations?.get(parts[0]) : null;
  return population && isMemberOf(id, population.id) ? population : null;
}

/** A part's name on the page: a declared entity's label, or a member's name (memberName), by its id. */
function partName(run, id) {
  const entity = run.entities.get(id), population = entity ? null : populationOfMember(run, id);
  return entity ? entity.label : population ? memberName(run, population, numberOf(id)) : id;
}

/**
 * A member's row in the tables the reader holds of its population: { epoch, table, row } of the epoch in force at a time
 * where it lists the member, else of the first epoch read that does; null where no table read lists it. Its life and
 * its parent are the same in every table that lists it (both validators hold it), so either says them.
 */
function memberRow(run, population, number, time, side) {
  const now = run.population(population.id, time, side);
  if (now.status === "read") {
    const row = rowOf(now.numbers, number);
    if (row >= 0) return { epoch: now.epoch, table: now, row, now: true };
  }
  for (const epoch of population.epochs) {
    const table = epochTable(run, population, epoch), row = table ? rowOf(table.numbers, number) : -1;
    if (row >= 0) return { epoch: epoch.epoch_id, table, row, now: false };
  }
  return null;
}

/**
 * The table of one epoch of a population, as the reader gives it at the epoch's start (`run.population`), or null while
 * it is not read: the reader's own answer, not its held tables.
 */
function epochTable(run, population, epoch) {
  const found = run.population(population.id, epoch.start_s, "at");
  return found.status === "read" && found.epoch === epoch.epoch_id ? found : null;
}

/**
 * The daughters of a member in the tables the reader holds of its population: each member whose parent is its number,
 * once, in order. A pass over each table's own columns: nothing is made for a member that is no daughter.
 */
function daughtersOf(run, population, number) {
  const found = new Set();
  for (const epoch of population.epochs) {
    const table = epochTable(run, population, epoch);
    if (!table?.has_parent) continue;
    for (let k = 0; k < table.count; k += 1) if (table.has_parent[k] && table.parent[k] === number) found.add(table.numbers[k]);
  }
  return [...found].sort((a, b) => a - b);
}

/**
 * A member of a population (populations@1), by its id (`bodies:17`), chosen by a press on its population's shape or by
 * its number: its life, its parent and its daughters from its population's tables, each a press away, and each of its
 * values at the time shown, how it was got, from the population's tracks at its row, and from its own where it is one
 * of the followed few. No entity stands for it: everything is read from the tables and the tracks when it is asked for.
 */
class PickedMember extends Picked {
  constructor(view, arm, id, population, memberId) {
    super(view, arm, id);
    this.population = population;
    this.member = memberId;
    this.number = numberOf(memberId);
  }

  get label() {
    return memberName(this.run, this.population, this.number);
  }

  /** Its recorded place: on its population's position track in the world, or its own frame's origin where it is followed. */
  place(time, side) {
    const run = this.run, source = sourceOf(run, this.member);
    if (source.none) return { none: source.none };
    if (source.role === "position") {
      const frameId = source.track.frames[source.place], found = inWorld(run, frameId, [0, 0, 0], time, side);
      return found.none ? found : { ...found, what: `the origin of its own recorded frame, “${frameId}”` };
    }
    const found = run.vector(source.track.id, time, side, { entity: this.member });
    if (!found.value) return { none: found.status === "loading" ? "it is being read" : `it has no recorded position at this time (${plainly(found.reason)})` };
    return { at: [...found.value], what: `its recorded position, “${source.track.label}”` };
  }

  describe() {
    const { run, population, member, number } = this, { time, side } = this.view.readAt(this.arm);
    const found = memberRow(run, population, number, time, side), name = (n) => memberName(run, population, n);
    const entity = run.entities.get(population.checked?.data?.entity_id);
    const facts = [...this.head(time, side), ["Its id", member], ["Kind", population.of.type], ["Counted as", `One individual, a member of ${entity?.label ?? population.id} (the population “${population.id}”)`]];
    // What draws it: a shape of its own (one of the followed few), else its population's shapes; a large sheet's cell, a
    // face of the sheet (spatial_sheet.js); a large sheet's junction, a band on its cells' edge or its seam.
    const own = [...run.shapes.values()].filter((shape) => shape.entity_id === member), crowd = [...run.shapes.values()].filter((shape) => shape.population_id === population.id), sheets = sheetsOfPopulation(run, population.id);
    const shown = (shape) => `${shape.kind}${shape.origin?.kind === "illustrative" ? " (an illustration)" : ""}`;
    const junction = population.joins ? run.member(member, time, side) : null, ends = junction?.status === "read" ? [junction.from, junction.to] : null;
    const endName = (id) => partName(run, id);
    const drawn = own.length
      ? `${own.map(shown).join(", ")}: its own, from its own tracks; its population's shape does not draw it again`
      : crowd.length
        ? `${crowd.map(shown).join(", ")}, its population's, one for each member`
        : sheets.length
          ? `${sheets.map((shape) => `a face of the surface of ${run.entities.get(shape.entity_id)?.label ?? shape.entity_id}${shape.origin?.kind === "illustrative" ? " (an illustration)" : ""}`).join(", ")}: the face its population's table puts it at, its row`
          : ends
            ? this.junctionDrawn(junction, endName, time, side)
            : "Not drawn: its population has no shape";
    const tracks = [...run.tracks.values()].filter((track) => track.population === population || track.entities?.includes(member));
    const drawnBy = own.length ? own : crowd.length ? crowd : sheets;
    facts.push(...this.detailFacts(member, tracks, drawnBy));
    facts.push(["Drawn as", drawn]);
    if (ends) facts.push(["Its first end", endName(ends[0])], ["Its second end", endName(ends[1])]);
    if (junction?.seam) facts.push(["Its seam", `From ${placeWords(junction.seam[0])} to ${placeWords(junction.seam[1])} ${run.view.coordinates.length_unit}, as its junctions' table states it`]);
    if (!found) facts.push(["Its life in the run", "No table of its population read so far lists it."]);
    else {
      const life = lifeOf(found.table, found.row), alive = found.now && livingAt(found.table, found.row, time, side);
      facts.push(["Its life in the run", `${life.birth_s === null ? "From the start" : `From ${seconds(life.birth_s)}`} ${life.death_s === null ? "to the end" : `until ${seconds(life.death_s)}`} · ${alive ? "alive at the time shown" : "not alive at the time shown"} · its population's table: ${found.now ? `the epoch ${found.epoch}, in force` : `the epoch ${found.epoch}; it is in no table at this time`}`]);
      const parent = found.table.has_parent && found.table.has_parent[found.row] ? found.table.parent[found.row] : null;
      facts.push(["Its parent", parent === null ? "None recorded" : name(parent)]);
    }
    const daughters = daughtersOf(run, population, number);
    facts.push(["Its daughters", daughters.length ? daughters.map(name).join(", ") : "None in the tables read"]);
    // Its values at the time shown, each with how it was got: its population's tracks at its row, and its own tracks; a
    // junction's quantity that is directed says which way it counts positive, between its two ends by name.
    for (const track of tracks) {
      const said = valueWords(run, track, time, side, track.population ? member : track.entities.indexOf(member), this.chosen(track));
      facts.push([`${track.label}${track.population ? "" : " (its own)"}`, `${said.text} · ${track.declared.origin.kind}${said.title ? ` · ${said.title}` : ""}`]);
      if (ends && track.directed) facts.push([`${track.label}, counted positive`, positiveWords(track.directed, endName(ends[0]), endName(ends[1]))]);
    }
    // A large sheet's cell: each quantity of its junctions, at each of them, with which way it counts positive.
    const joined = sheets.length ? junctionsOf(run, population, number, time, side) : [];
    for (const track of [...new Set(joined.map((item) => item.population))].flatMap((joining) => [...run.tracks.values()].filter((item) => item.population === joining && item.kind === "quantity"))) {
      const here = joined.filter((item) => item.population === track.population).map((item) => {
        const said = valueWords(run, track, time, side, item.id, this.chosen(track)), [first, second] = item.first ? [this.label, endName(item.other)] : [endName(item.other), this.label];
        return `${endName(item.id)}, with ${endName(item.other)}: ${said.text}${track.directed ? `, counted positive ${positiveWords(track.directed, first, second).replace(/^From/, "from")}` : ""}`;
      });
      facts.push([`${track.label}, at its junctions`, `${here.join(" · ")} · ${track.declared.origin.kind}`]);
    }
    // What of it is drawn for context, last.
    facts.push(...illustrationFacts(run, drawnBy));
    const opens = [];
    if (ends) opens.push({ title: "Its two ends", items: ends.map((id) => ({ id: entityId(run.id, id), label: endName(id) })), count: null });
    if (joined.length) opens.push({ title: "Its junctions", items: joined.map((item) => ({ id: entityId(run.id, item.id), label: `${endName(item.id)}, with ${endName(item.other)}` })), count: joined.length });
    if (found?.table.has_parent && found.table.has_parent[found.row]) opens.push({ title: "Its parent", items: [{ id: entityId(run.id, `${population.id}:${found.table.parent[found.row]}`), label: name(found.table.parent[found.row]) }], count: null });
    if (daughters.length) opens.push({ title: "Its daughters", items: daughters.map((n) => ({ id: entityId(run.id, `${population.id}:${n}`), label: name(n) })), count: daughters.length });
    if (entity) opens.push({ title: "Its population", items: [{ id: entityId(run.id, entity.id), label: entity.label }], count: null });
    const illustration = drawnBy.some(isDrawn) ? `Its shape is an illustration: the run records ${this.label}'s place and its quantities, not its form.` : null;
    // A member's own entries are its population's entity's and its population's tracks' (the member has no entity of its own).
    const said = this.modelledPart(entity?.id ?? member, tracks, drawnBy, this.label, illustration, () => [], { member, population: population.id });
    return this.panel(this.label, facts, "A member of a population, by its number: its life, its parent and its values are its population's tables' and tracks', read at its row.", { opens, ...said });
  }

  /**
   * Where a large sheet's junction is drawn at a time (spatial_sheet.js), from what the reader gives of it (RunView.member):
   * by its seam where it states one; else on the edge its two cells share, where both ends are cells of a sheet drawn and
   * they share one; else, as an explicit junction with an end that has no shape, nowhere, and why.
   */
  junctionDrawn(junction, endName, time, side) {
    const run = this.run;
    if (junction.seam) return "its seam: a rod from one place to the other, as a segment is drawn, its width the picture's own";
    const cells = [junction.from, junction.to].every((id) => isMemberOf(id, this.population.joins));
    if (!cells) return `Not drawn: one of its ends is ${endName([junction.from, junction.to].find((id) => !isMemberOf(id, this.population.joins)))}, a declared part and no cell of the sheet, and it states no seam`;
    for (const shape of sheetsOfPopulation(run, this.population.joins)) {
      const surface = run.surface(shape.domain_id, time, side);
      if (surface.faceNumbers && shareEdge(surface, numberOf(junction.from), numberOf(junction.to))) return `a band on the edge between ${endName(junction.from)} and ${endName(junction.to)}, a form of the picture's own`;
    }
    return "Not drawn: its two cells share no edge at this time, and it states no seam";
  }
}

/**
 * An entry of a run's physical approximations, by its id (`spatial-entry:<run>:<entry>`, and `@<entity>` where it was
 * opened from a part's card): in each arm shown, that arm's entry of this id under the arm's name, side by side where two
 * runs are shown (an arm with none says so), as the reader pairs them where the two are a comparison of the kind
 * `models`; each with its pieces, its numbers as it ran and what it reads and sets (read for the part it was opened from,
 * and for the part of the same id in the other run); what it applies to, each part a press away, marked in the scene by
 * the view (an entry of the whole run marks nothing, and says so). `kept` is the entry as the reader keeps it.
 */
class PickedEntry extends Picked {
  constructor(view, arm, id, kept, from) {
    super(view, arm, id);
    this.kept = kept;
    this.entry = kept.entry; // as the run wrote it
    this.from = from; // the entity whose card it was opened from, or null
  }

  get label() {
    return nameOf(this.kept);
  }

  /** An entry is no thing with a place. */
  place() {
    return { none: "an entry of how the run is modelled has no place" };
  }

  describe() {
    const { run, entry, from, view } = this, { time, side } = view.readAt(this.arm), arms = view.arms;
    const library = libraryOf(view.pageScene), pairing = view.inspector.pairingFor();
    // The part the values are read for: the one it was opened from, and in another run the part of the same id there.
    const whoIn = (other) => (from && other.entities.has(from) ? { entity: from } : null);
    const sides = sidesOf(arms, entry.id, pairing).map(({ arm, kept }) => ({
      arm,
      runId: arm.run.id,
      label: arm.label,
      entry: kept ? { id: kept.id, name: nameOf(kept), fields: fieldsOf(kept.entry), ...statedOf(arm.run, kept, { library, part: whoIn(arm.run) }) } : null,
      applies: kept ? appliesWords(arm.run, kept.entry) : null,
      none: kept ? null : `${arm.label} states no entry “${entry.id}” of how it is modelled: nothing of the other run's stands in its place.`,
      from: from && arm.run.entities.has(from) ? from : null,
    }));
    const marked = markedBy(run, entry);
    const markedWords = marked === null ? "It speaks of the whole run: nothing in the scene is marked for it." : marked.size ? `What it applies to is marked in the scene (${marked.size} ${marked.size > 1 ? "parts" : "part"}).` : "Nothing it applies to has a shape in the scene.";
    const facts = [...this.head(time, side), ["An entry of", "How the run is modelled: one of its physical approximations (section 10.3)"], ["Its id", entry.id], ["It applies to", appliesWords(run, entry)]];
    if (arms.length > 1) facts.push(["In the runs shown", sides.map((one) => `${one.label}: ${one.entry ? "states it" : "states none of this id"}`).join("; ")]);
    const opens = [];
    if (marked?.size) opens.push({ title: "What it applies to", items: [...marked].slice(0, POINTS_LISTED).map((id) => ({ id: entityId(run.id, id), label: run.entities.get(id)?.label ?? id })), count: marked.size });
    if (from && run.entities.has(from)) opens.push({ title: "Opened from", items: [{ id: entityId(run.id, from), label: run.entities.get(from).label }], count: null });
    const made = sourceWords(view.pkg?.source?.() ?? null);
    const lead = () => {
      const live = view.inspector.liveFor(this.id);
      for (const one of sides) one.at = view.readAt(one.arm);
      return view.inspector.drawnLead(entryLead(sides, { marked: markedWords, library, made, live, pairedBy: pairing?.comparison ?? null }));
    };
    return this.panel(nameOf(this.kept), facts, "How the run says this is modelled, in its own words: each field under its own name.", { opens, modelled: { sides, marked: marked ? [...marked] : null, paired: pairing?.comparison ?? null }, lead });
  }
}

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
    // A part a body model draws that no port binds (spatial_body.js, `pictured`): it says that it is the picture's own.
    const pictured = this.view.bodies?.pictured?.(id);
    if (pictured) return pictured;
    // An entry of how a run is modelled, by its id: an entry its run states.
    const asked = parseEntryId(id);
    if (asked) {
      const arm = this.view.arms.find((item) => item.run.id === asked.runId), kept = arm ? arm.run.modelledEntry(asked.entryId) : null;
      return kept ? new PickedEntry(this.view, arm, id, kept, asked.from) : null;
    }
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
    if (entity) return new PickedEntity(this.view, arm, id, entity);
    // A member of a population, by its id's form alone: what its tables say of it is read when it is asked for, so that
    // a member chosen stays chosen across a change of epoch and from an address, before its tables are read.
    const population = populationOfMember(arm.run, named.entityId);
    return population ? new PickedMember(this.view, arm, id, population, named.entityId) : null;
  }

  has(id) {
    return Boolean(this.find(id));
  }

  /**
   * The parts of each arm, for the page's index: an arm's label over its parts where two are shown. Each part is listed
   * by its id and its label, which is all the list reads (src/ui/index.js); its panel is made when it is chosen. A run of
   * many parts (a sheet of thousands of cells) has its first LISTED shown, and typing searches all of them. A population
   * is one line, its own entity's, with how many of its members are alive at the playhead (the viewer's count, from the
   * saved lives); its members are never listed one by one. `query`, the words typed in the list (where the page gives
   * them), finds a member by its number: "17", "body 17" or "bodies:17", listed where a table read holds it.
   */
  sections(query = "") {
    const view = this.view;
    return view.arms.map((arm) => {
      const run = arm.run, { time, side } = view.readAt(arm);
      const entities = Array.from(run.entities.values(), (entity) => ({ id: entityId(run.id, entity.id), label: this.partWords(run, entity, time, side), kind: "part" }));
      for (const found of this.membersAsked(run, query)) entities.unshift(found);
      return { label: view.arms.length > 1 ? arm.label : "Parts", limit: LISTED, entities };
    }).concat(this.modelledSections());
  }

  /** What each run shown models, for the list of parts: each entry by its label (else its id), with what it applies to, a press away. */
  modelledSections() {
    return this.view.arms.flatMap((arm) => {
      const entries = arm.run.physical().map((kept) => ({ id: entryCardId(arm.run.id, kept.id), label: `${nameOf(kept)}: ${appliesWords(arm.run, kept.entry)}`, kind: "part", keywords: kept.id }));
      return entries.length ? [{ label: `What ${this.view.arms.length > 1 ? `${arm.label} models` : "the run models"}`, limit: LISTED, entities: entries }] : [];
    });
  }

  /**
   * What follows the playhead on the card drawn now, of the part or entry `id`: the values of the picture of what an entry
   * reads and sets (each { element, read, arm }), and the card's facts (followFacts). Begun anew with each card the panel
   * draws; `drawnLead` keeps the card's lead, by which its panel is found.
   */
  liveFor(id) {
    this.live = { id, lead: null, items: [], written: -Infinity };
    return this.live.items;
  }

  drawnLead(element) {
    if (this.live) this.live.lead = element;
    return element;
  }

  /**
   * Say the card's values and facts again at the playhead (the card's readout, at each drawn frame): at most four times a
   * second while the run plays, and only what changed is written, in place. The quarter second is kept from the end of
   * the last writing, not its start: the work before a write differs from frame to frame (more on a slower or busier
   * machine), and timed from its start two writes could fall nearer than a quarter second.
   */
  readoutLive() {
    const live = this.live, view = this.view;
    if (!live?.lead?.isConnected) return; // no card, or it was drawn again, or closed
    const clock = () => (typeof performance !== "undefined" ? performance.now() : Date.now());
    if (view.player.playing && clock() - live.written < 250) return;
    live.written = clock();
    const at = new Map();
    for (const item of live.items) {
      if (!at.has(item.arm)) at.set(item.arm, view.readAt(item.arm));
      const { time, side } = at.get(item.arm), said = item.read(time, side), value = said.value === undefined || said.value === null ? "" : String(said.value);
      if (item.element.textContent !== said.text) item.element.textContent = said.text;
      if (item.how && item.how.textContent !== (said.title ?? "")) item.how.textContent = said.title ?? "";
      if (item.element.dataset.value !== undefined && item.element.dataset.value !== value) item.element.dataset.value = value;
    }
    this.followFacts(live);
    live.written = clock(); // the writing's end, from which the next quarter second is kept
  }

  /**
   * The card's facts at the playhead (its run time, its values, its state, its life): the part described again at the time
   * shown, and each fact's words written in place where they changed. Where the facts are others than those drawn (one
   * came or went), the panel is drawn again, its scroll kept.
   */
  followFacts(live) {
    const body = live.lead.closest(".panel-body"), list = body?.querySelector(":scope > .facts"), facts = this.find(live.id)?.describe()?.facts;
    if (!list || !facts) return;
    const terms = [...list.querySelectorAll(":scope > dt")];
    if (terms.length !== facts.length || facts.some(([label], k) => terms[k].textContent !== label)) {
      const panel = body.parentElement, top = body.scrollTop;
      this.view.onPanel?.();
      const again = panel?.querySelector(":scope > .panel-body");
      if (again) again.scrollTop = top;
      return;
    }
    facts.forEach(([, value], k) => {
      const dd = terms[k].nextElementSibling;
      if (dd.textContent !== String(value)) dd.textContent = value;
    });
  }

  /**
   * The two runs shown, as the reader pairs their entries where they are the two cases of a comparison of the kind
   * `models` that is chosen (ReplayPackage.modelPairs; spatial_modelled.js, pairingOf), or null. The reader's answer is
   * asked once for each comparison and pair of cases; until it comes, each run's entries stand by their ids, and the card
   * and the panel are drawn again once it is there.
   */
  pairingFor() {
    const view = this.view, shown = view.comparing?.shown?.();
    if (!shown || shown.comparison.kind !== "models" || view.arms.length !== 2 || !view.pkg?.modelPairs) return null;
    const cases = view.arms.map((arm) => view.comparing.caseOf(arm.run)), key = [shown.id, ...cases].join("\n");
    this.pairs ??= new Map();
    let held = this.pairs.get(key);
    if (!held) {
      this.pairs.set(key, (held = { pairs: undefined }));
      view.pkg.modelPairs(shown.id, cases).then(
        (pairs) => {
          held.pairs = pairs;
          view.onChrome?.();
          if (view.selected) view.onPanel?.();
        },
        () => (held.pairs = null)
      );
    }
    return held.pairs ? pairingOf(held.pairs, view.arms) : null;
  }

  /** A part's line in the list: its label, and for a population's own entity, its members alive at the time (the viewer's count). */
  partWords(run, entity, time, side) {
    const populations = [...(run.populations?.values() ?? [])].filter((item) => item.checked?.data?.entity_id === entity.id);
    const counts = populations.map((population) => [population, run.population(population.id, time, side)]).filter(([, table]) => table.status === "read");
    if (!counts.length) return entity.label;
    // An entity of several populations (a large sheet's junctions, in three tables) says each one's count, by its id.
    const said = counts.map(([population, table]) => `${aliveCount(table, time, side).toLocaleString("en-US")}${counts.length > 1 ? ` (${population.id})` : ""}`).join(", ");
    return `${entity.label}: ${said} alive at ${seconds(time)} (the viewer's count)`;
  }

  /**
   * The members of a run's populations a typed query names by number, each a line of the list: { id, label, kind }.
   * A member is found where a table of its population read so far lists it; nothing is made for any other member.
   */
  membersAsked(run, query) {
    const words = String(query ?? "").trim().toLowerCase(), out = [];
    for (const population of run.populations?.values() ?? []) {
      const said = new RegExp(`^(?:${population.id.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}:|${population.of.label.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\s+)?(0|[1-9][0-9]{0,9})$`).exec(words);
      if (!said) continue;
      const number = Number(said[1]);
      if (!population.epochs.some((epoch) => rowOf(epochTable(run, population, epoch)?.numbers ?? [], number) >= 0)) continue;
      out.push({ id: entityId(run.id, `${population.id}:${number}`), label: memberName(run, population, number), kind: "part", keywords: words });
    }
    return out;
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
