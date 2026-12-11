// What the reader holds a play package to before it plays it: the reader's own validator.
//
// It is written apart from the tools' validator (tools/check_replay_package.py) and must agree with it, code for
// code, on every conformance fixture (tests/spatial_replay.test.mjs). Each function reads one document that is
// already parsed, and says each thing wrong through `add(code, says, file, field)`. What needs an array's values
// (times in order, a support's ends, a chunk's time bounds, unit quaternions and directions, samples inside a life)
// is checked when the chunk or the row is read, and by the whole check (package.js, RunView.verify).
//
// One thing said here waits on the values: a track's array that fits its role but for its number of rows, which is not
// its segment's times' as the index declares them. It is said with a fifth argument, `{ rowsOf: "<stream>\n<segment>" }`,
// and a reader does not play such a track. The whole check drops it again where that segment's times themselves cannot be
// read (rule 15 of schema/SPATIAL_REPLAY.md: no track's rows are held to such times), as the tools' validator, which
// reads the times first, never says it there.
//
// It holds the documents and the tracks of the contract at revision 2.0 (schema/SPATIAL_REPLAY.md): the formats @3, the
// schema version 3.0.0, and a document of an earlier revision named as such; comparisons; a field given by a rule or on a
// grid, with a quantity's sampled_from (checkFields, checkSampled) and an exchange between bodies and a field; storage:
// each chunk's least and most of an array a scale is read from (chunk.range: checkRanges where an array is named,
// rangesWrong where its rows are read, by the whole check), no map of an entity axis or of a sample axis
// (array.descriptor), and the layout of bricks (bricksWrong, array_bricks@1); populations (PopulationDomain, Known,
// Lives): a domain of the kind population and its epochs' tables (population.table: their form here, their values by the
// whole check, tableWrong and tablesWrong), a track and a shape of a population (population.track, population.shape), a
// member's derived id taken where an entity's is (entity.id: its form here, its number against the tables by the whole
// check, memberIdsWrong), a pose of a population that drives no frame, and populations@1 by presence; a large sheet
// (SurfaceDomain.checkFaces, PopulationDomain.checkJoins) and a summary over a population (summaryProblem,
// quantity.summary); and body models and what models a part. It names a track of a kind it does not read as a problem.

import { CAPABILITIES, DTYPES, FORMATS, MANIFEST_FILE, NAMES, SENTENCE_LIMIT, brickCounts, brickExtent, codePoints, cutSentence, firstOf, withinIdLimit, isCapability, isCount, isDigest, isId, isNamespaced, isNumber, isText, isWhole, joinPath, folderOf, memberId, memberNumber, memberParts, own, ownValue, rowBytes, safePath, sameTime } from "./contract.js";
import { norm } from "./math.js";
import { isEntityId } from "./presentation.js";

const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
// A path of a machine (ASCII classes, as the tools' validator matches them), the form of a schema version and of the
// time a package was made, and a category's number: all from the table of names.
const MACHINE = new RegExp(NAMES.patterns.machine);
const CREATED = new RegExp(NAMES.patterns.created);
const VERSION = new RegExp(NAMES.patterns.version);
/** A list a document gives under a key of its own, where it is a list; else none. */
const listOf = (data, key) => (own(data, key) && Array.isArray(data[key]) ? data[key] : []);
/** Where a quantity's values lie: `entity` unless the track says another (a value that is not a word is `entity` here). */
const associationOf = (track) => (own(track, "association") && typeof track.association === "string" ? track.association : "entity");

/**
 * Where a quantity's values lie (section 8.4), by its association: the axis after `sample` that its values and its mask
 * run along, and, on the elements of a domain, how the track says where they lie: `by`, the field that names the domain
 * itself (domain_id) or the track whose elements it shares (curve_track_id, a track of the kind `follows`). The
 * capability each needs is the name table's (quantity_associations). A kind of track that lies on a domain's elements
 * says the same in what TRACKS gives for it, under `place`. The tools' validator holds the same table (PLACES).
 */
const ON_ENTITIES = Object.freeze({ axis: "entity" });
export const PLACES = Object.freeze({
  entity: ON_ENTITIES,
  material_point: Object.freeze({ axis: "point", by: "curve_track_id", follows: "curve" }),
  face: Object.freeze({ axis: "face", by: "domain_id" }),
  vertex: Object.freeze({ axis: "vertex", by: "domain_id" }),
});
const CURVE_PLACE = Object.freeze({ axis: "point", by: "domain_id" }); // a curve's own place: its points, in the domain it names
const SURFACE_PLACE = Object.freeze({ axis: "vertex", by: "domain_id" }); // a moving surface's: its vertices, in the domain it names

/** Where a track's values lie: its quantity's association, or its kind's place; its entities where neither says another. */
export const liesOn = (track) => (track?.kind === "quantity" ? ownValue(PLACES, associationOf(track)) ?? ON_ENTITIES : own(TRACKS, track?.kind) ? TRACKS[track.kind](track).place ?? ON_ENTITIES : ON_ENTITIES);

/**
 * The axis after `sample` that a track's values and its mask run along: the points of a curve for a curve, its material
 * frames and a quantity on its points; the track's entities for every other track.
 */
export const elementAxis = (track) => liesOn(track).axis;

/** The capability a track needs of its reader: by its kind, and for a quantity by where it lies. */
export const capabilityOf = (track) => (track.kind === "quantity" ? (ownValue(NAMES.quantity_associations, associationOf(track)) ?? NAMES.track_capability.quantity) : ownValue(NAMES.track_capability, track.kind));

/** A quantity track's `quantity` where it is an object; else an empty one (what is wrong is said by its check). */
const quantityOf = (track) => (track?.kind === "quantity" && isObject(track.quantity) ? track.quantity : {});

/**
 * Every capability a track needs of its reader, decided by its declaration alone: its kind's (capabilityOf), and for a
 * quantity each that a field of it needs wherever it gives the field, whatever it gives (the name table's
 * quantity_field_capability: a reader of revision 1.6 would pass the field over). Sorted, each once.
 */
export function trackNeeds(track) {
  const quantity = quantityOf(track), needs = new Set([capabilityOf(track)]);
  for (const [key, need] of Object.entries(NAMES.quantity_field_capability)) if (own(quantity, key)) needs.add(need);
  // A track that names a population needs its reader, whatever it names (revision 2.0, step 5).
  if (own(track, "population_id")) needs.add(NAMES.populations_capability);
  return [...needs].sort();
}

/** The axis of a quantity's members (quantity_members@1): last, after its entities or a domain's elements. The quantity
 *  lists its members once, so no array maps the axis, as an epoch lists a surface's faces and vertices. */
export const MEMBER_AXIS = "member";

/**
 * The ids of a quantity's members where it lists them as the contract does: a list of at least one object, each of a
 * member_id of the id form, once in the list, and a label in words. Null where it lists none, or lists them otherwise
 * (said by the quantity's check). Their number is the length of the list read, never a number a package declares.
 */
export function membersOf(track) {
  return listedMembers(quantityOf(track));
}

/** The ids of a quantity object's members where it lists them as the contract does (membersOf, of the object). */
function listedMembers(quantity) {
  const members = ownValue(quantity, "members");
  if (!(Array.isArray(members) && members.length > 0 && members.every((member) => isObject(member) && isId(member.member_id) && isText(member.label)))) return null;
  const ids = members.map((member) => member.member_id);
  return new Set(ids).size === ids.length ? ids : null;
}

/** Whether a quantity object gives members it cannot have: a list that is not the contract's, or members of a vector or
 *  of a category (only a quantity of numbers has them). */
function wrongMembers(quantity) {
  return own(quantity, "members") && (listedMembers(quantity) === null || quantity.role === "categorical" || own(quantity, "components"));
}

/** Whether a quantity track gives members it cannot have (wrongMembers). Its rows are not read: neither validator reads
 *  them on. */
export function membersWrong(track) {
  return wrongMembers(quantityOf(track));
}

/**
 * Whether a quantity object is the contract's: its meaning and its unit in words and a role of the table; a category's
 * names of its numbers; a vector's components and basis frame; a quantity of numbers' members where it lists them; and
 * how it is signed where it says. Held by one code for a quantity track's object and a field's (FIELDS.md); what is
 * wrong is said as quantity.field by the one that holds it. The tools' validator holds the same (quantity_sound).
 */
function quantitySound(quantity) {
  let ok = isObject(quantity) && isText(quantity.meaning) && isText(quantity.unit) && NAMES.quantity_roles.includes(quantity.role);
  if (ok && quantity.role === "categorical") ok = isObject(quantity.categories) && Object.keys(quantity.categories).length > 0 && Object.entries(quantity.categories).every(([key, value]) => CATEGORY.test(key) && isText(value));
  // A vector names its components, x, y and z, and the frame they are in (whether it is declared is held with the frames).
  ok = ok && (!own(quantity, "components") || (JSON.stringify(quantity.components) === JSON.stringify(NAMES.component_axes.xyz) && isId(quantity.basis_frame_id) && quantity.role !== "categorical"));
  // A quantity of numbers may list its members, each an id once with a label in words; a vector or a category none.
  ok = ok && !wrongMembers(quantity);
  // How a quantity of junctions is signed, where it says (that its entities are junctions is held with the relationships):
  // a sign has a meaning on numbers, each member of a quantity of members alike; none on a category, whose numbers are
  // names, nor on a vector, whose components say its direction in its basis frame already.
  ok = ok && (!own(quantity, "directed") || (NAMES.directions.includes(quantity.directed) && quantity.role !== "categorical" && !own(quantity, "components")));
  // A summary over a population (revision 2.0, step 5) is held with the view's populations and tracks (quantity.summary:
  // summaryProblem).
  return ok;
}
/** What a quantity object gives, in words: the sentence of quantity.field, after the thing whose quantity it is. */
const QUANTITY_WORDS = `gives its meaning and its unit in words, a role of ${NAMES.quantity_roles.join(", ")}; a category names each of its numbers, and a vector (not a category) its components ${JSON.stringify(NAMES.component_axes.xyz)} and its basis frame; a quantity of numbers its members, where it lists them, as a list of at least one, each a member_id once and a label in words; and how it is signed, where it says, as one of ${NAMES.directions.join(", ")}, on a quantity of numbers (not a category or a vector)`;

/**
 * The number of places a track's arrays have along an axis after `sample`, where the track says it: its entities (`ids`,
 * as the track names them), a component axis's components, its quantity's members (where it lists them as the contract
 * does). Null where another holds it (a domain's elements, held with their epoch) or nothing says it.
 */
export function axisLength(axis, track, ids) {
  if (axis === "entity") return (ids || []).length;
  if (own(NAMES.component_axes, axis)) return NAMES.component_axes[axis].length;
  if (axis === MEMBER_AXIS) return membersOf(track)?.length ?? null;
  return null;
}

/**
 * The kinds of track this reader reads so far. Each gives, for a track, its arrays (the axes after `sample`, the dtypes
 * it may have) and the policies each of them may use, under the same name in the track's `interpolation`: a category
 * is whole numbers and is never interpolated, and a vector quantity is three 64-bit numbers. `unit` names the array
 * whose rows are unit vectors or unit quaternions, held to the contract's bound on their norm; `maskedExempt`, that a
 * masked row of it is exempt (a direction may be left undefined where it is masked; a quaternion is a unit quaternion
 * wherever it is stored). A curve's material coordinates are a static array of their own (arrays.material), held with
 * the curve's epochs, not here. 32-bit coordinates are not read yet: they need a stated error budget (section 7.2).
 */
export const TRACKS = {
  phase: () => ({ arrays: { value: { axes: ["entity"], dtypes: ["float64"] } }, policies: { value: ["phase_linear", "hold", "sample_only"] } }),
  // A quantity of numbers that lists members has one more axis, last, of its members.
  quantity: (track) => {
    const base = elementAxis(track);
    if (track.quantity?.role === "categorical") return { arrays: { value: { axes: [base], dtypes: ["uint8", "int32", "uint32"] } }, policies: { value: ["hold", "sample_only"] } };
    if (own(track.quantity, "components")) return { arrays: { value: { axes: [base, "xyz"], dtypes: ["float64"] } }, policies: { value: ["linear", "hold", "sample_only"] } };
    if (own(track.quantity, "members")) return { arrays: { value: { axes: [base, MEMBER_AXIS], dtypes: ["float64", "float32"] } }, policies: { value: ["linear", "hold", "sample_only"] } };
    return { arrays: { value: { axes: [base], dtypes: ["float64", "float32"] } }, policies: { value: ["linear", "hold", "sample_only"] } };
  },
  rigid_pose: () => ({
    arrays: { position: { axes: ["entity", "xyz"], dtypes: ["float64"] }, orientation: { axes: ["entity", "xyzw"], dtypes: ["float64"] } },
    policies: { position: ["linear", "hold", "sample_only"], orientation: ["slerp", "hold", "sample_only"] },
    unit: "orientation",
    maskedExempt: false,
  }),
  position: () => ({ arrays: { value: { axes: ["entity", "xyz"], dtypes: ["float64"] } }, policies: { value: ["linear", "hold", "sample_only"] } }),
  direction: () => ({ arrays: { value: { axes: ["entity", "xyz"], dtypes: ["float64"] } }, policies: { value: ["slerp", "hold", "sample_only"] }, unit: "value", maskedExempt: true }),
  curve: () => ({ arrays: { points: { axes: ["point", "xyz"], dtypes: ["float64"] } }, policies: { points: ["linear", "hold", "sample_only"] }, place: CURVE_PLACE }),
  material_frames: () => ({ arrays: { orientation: { axes: ["point", "xyzw"], dtypes: ["float64"] } }, policies: { orientation: ["slerp", "hold", "sample_only"] }, unit: "orientation", maskedExempt: false, place: PLACES.material_point }),
  // A surface's vertices where it moves: three numbers for each of its epoch's vertices, in the frame of its domain, in
  // the epoch each entry names (what joins them is the epoch's own).
  surface: () => ({ arrays: { vertices: { axes: ["vertex", "xyz"], dtypes: ["float64"] } }, policies: { vertices: ["linear", "hold", "sample_only"] }, place: SURFACE_PLACE }),
  // A field's samples on a grid (revision 2.0, step 6): values over the grid's z, y and x, and its members last where its
  // field lists them (fieldRoles, with the view), held to the grid once the fields are read.
  field: () => fieldRoles(null),
  // An exchange between bodies and a field (revision 2.0, step 6): cells and amounts over its bodies and its slots, its
  // amounts with its field's members last where the field lists them (exchangeRoles, with the view), held to the field's
  // grid once the fields are read.
  exchange: () => exchangeRoles(null),
};

/**
 * The arrays of an exchange (FIELDS.md, "An exchange between bodies and a field") and the policies each may use: `cell`,
 * a cell's number for each body and slot, uint32; `amount`, what moved with it, float64 or float32, with a last axis of
 * its field's members where the field lists `members` (a list, or null); both sample_only. Its mask is over [sample,
 * entity]. The tools' validator holds the same (exchange_roles).
 */
export function exchangeRoles(members) {
  const amount = members ? ["entity", NAMES.slot_axis, MEMBER_AXIS] : ["entity", NAMES.slot_axis];
  return { arrays: { cell: { axes: ["entity", NAMES.slot_axis], dtypes: ["uint32"] }, amount: { axes: amount, dtypes: ["float64", "float32"] } }, policies: { cell: ["sample_only"], amount: ["sample_only"] } };
}

/** What is wrong with an exchange's own fields, in words, or null (exchange_amount_wrong): its field by an id, and its amount. */
export function exchangeAmountWrong(track) {
  if (!isId(ownValue(track, "field_id"))) return `names no field by an id (field_id): it gives ${pyRepr(ownValue(track, "field_id"))}`;
  const amount = ownValue(track, "amount"), keys = NAMES.exchange_amount_keys;
  let good = isObject(amount) && Object.keys(amount).length === keys.length && keys.every((key) => own(amount, key));
  good = good && isText(amount.meaning) && isText(amount.unit);
  if (!(good && NAMES.exchange_positive.includes(amount.positive))) return `gives no amount {meaning, unit, positive}: its meaning and its unit in words, positive ${NAMES.exchange_positive.join(" or ")}`;
  return null;
}

/**
 * The arrays of a field's track (FIELDS.md, "The samples: a track of kind field") and the policies its values may use:
 * its values over the grid's z, y and x, float32 or float64, with a last axis of members where its field lists `members`
 * (a list, or null). The tools' validator holds the same (field_roles).
 */
export function fieldRoles(members) {
  return { arrays: { value: { axes: members ? [...NAMES.grid_axes, MEMBER_AXIS] : [...NAMES.grid_axes], dtypes: ["float64", "float32"] } }, policies: { value: ["linear", "hold", "sample_only"] } };
}

/** The field a field's track names, as the view declares it (the first with that id), or null (field_declared). */
export function fieldDeclared(view, track) {
  const named = ownValue(track, "field_id");
  return (Array.isArray(view?.fields) ? view.fields : []).find((field) => isObject(field) && typeof named === "string" && field.field_id === named) ?? null;
}
const CATEGORY = new RegExp(NAMES.patterns.category); // a category's number, written as a JSON object's key: whole, with no leading zero

/** The numbers a categorical quantity names, as their words, where its categories are sound; else null. */
export function categoriesOf(track) {
  const quantity = track?.quantity, names = quantity?.categories;
  if (quantity?.role !== "categorical" || !(isObject(names) && Object.keys(names).length > 0 && Object.keys(names).every((key) => CATEGORY.test(key)))) return null;
  return names;
}
/**
 * The dimensions of shapes, in three tables that the tools' validator holds the same (a test compares them), so that a
 * later form is one entry of SHAPES here and there, and one of the name table's shape_capability.
 *   RULES: what each rule asks of a value: a number above 0, three numbers each above 0, three numbers that are a unit
 *     vector (their norm is held after, by rule 7, as unit.norm), one of two words, or two places of three numbers.
 *   DIMENSIONS: the one rule of each dimension, by its name.
 *   SHAPES: each kind's dimensions (each required, in its shape's frame), whether it has an inside (and so may say
 *     `see_through`), its one rule across its dimensions (ACROSS), or null, and whether it may say where it stands
 *     (`position`). A rule across dimensions is held once its unit vectors are units.
 * A marker and a heading glyph also stand at a static position or follow a position track, and a heading glyph follows a
 * direction track: it is drawn along the heading with its roll unknown (7.3). A polyline and a tube follow a curve track:
 * the recorded centerline, the tube of a radius about it (section 8.2). A surface draws a domain of the kind surface: its
 * faces, as its epoch in force gives them (SHAPE_DOMAINS). A segment is a straight line between its two ends, which say
 * where it is: it has no position of its own (junctions@1: the seam of a junction whose two ends share no edge). Every
 * other kind is centred on its shape's position (the frame's origin where it gives none), as a capsule is: a cone's base
 * half its length behind it and its tip half ahead along its axis, a helix from half its length behind to half ahead.
 */
export const HANDS = Object.freeze(["right", "left"]); // a helix's hand: as a right-handed or a left-handed screw going along its axis
const RULES = Object.freeze({
  positive: (value) => isNumber(value) && value > 0,
  positives: (value) => Array.isArray(value) && value.length === 3 && value.every((item) => isNumber(item) && item > 0),
  unit: (value) => Array.isArray(value) && value.length === 3 && value.every(isNumber),
  hand: (value) => typeof value === "string" && HANDS.includes(value),
  places: (value) => Array.isArray(value) && value.length === 2 && value.every((end) => Array.isArray(end) && end.length === 3 && end.every(isNumber)),
});
/** What each rule says of a dimension, in words (for the sentences). */
const RULE_WORDS = Object.freeze({ positive: "a number above 0", positives: "three numbers, each above 0", unit: "three numbers, a unit vector, rule 7", hand: "right or left", places: "two places, each three numbers" });
export const DIMENSIONS = Object.freeze({ radius: "positive", length: "positive", pitch: "positive", tube_radius: "positive", radii: "positives", size: "positives", axis: "unit", start: "unit", hand: "hand", ends: "places" });
/** A ring's or a helix's tube is thinner than its radius: tube_radius less than radius. */
const thinner = (shape) => shape.tube_radius < shape.radius;
/** A helix's tube is thinner than its radius, and its start lies at a right angle to its axis: the two unit vectors' dot
 *  product within rule 7's bound of 0 (written out, term by term, as the tools' validator writes it). */
const coiled = (shape) => {
  const a = shape.axis, s = shape.start;
  return thinner(shape) && Math.abs(a[0] * s[0] + a[1] * s[1] + a[2] * s[2]) <= NAMES.unit_norm_bound.json;
};
/** A segment's two ends are not one place: they differ in some part, as 64-bit numbers (+0 and -0 are one number). */
const apart = (shape) => [0, 1, 2].some((k) => shape.ends[0][k] !== shape.ends[1][k]);
/** Each rule across a form's dimensions: what holds, and its words. */
const ACROSS = Object.freeze({
  thinner: { holds: thinner, words: "its tube_radius less than its radius" },
  coiled: { holds: coiled, words: "its tube_radius less than its radius, and its start at a right angle to its axis within rule 7's bound" },
  apart: { holds: apart, words: "its two ends not one place" },
});
const form = (fields, inside, across = null, placed = true) => Object.freeze({ fields: Object.freeze(fields), inside, across, placed });
export const SHAPES = Object.freeze({
  sphere: form(["radius"], true),
  capsule: form(["axis", "length", "radius"], true),
  marker: form([], false),
  axes: form(["length"], false),
  heading_glyph: form(["length", "radius"], false),
  polyline: form([], false),
  tube: form(["radius"], true),
  surface: form([], true),
  ellipsoid: form(["radii"], true), // its three radii along its frame's x, y and z
  cylinder: form(["axis", "length", "radius"], true), // flat ends; a disc is a short one
  ring: form(["axis", "radius", "tube_radius"], true, "thinner"), // in the plane across its axis; radius to its tube's middle
  cone: form(["axis", "length", "radius"], true), // its axis from its base to its tip; radius of its base
  box: form(["size"], true), // its three sizes along its frame's x, y and z
  helix: form(["axis", "radius", "pitch", "length", "tube_radius", "hand", "start"], true, "coiled"), // start: from its axis to it at its low end
  segment: form(["ends"], false, "apart", false), // a straight line from its first end to its second, in its frame
});
/** The capabilities a shape needs of its reader, decided by its declaration alone, sound or not: its kind's (the name
 *  table's shape_capability), and see_through's wherever it is given, whatever it gives. */
function shapeNeeds(shape) {
  if (!isObject(shape)) return [];
  const needs = new Set();
  if (typeof shape.kind === "string" && own(NAMES.shape_capability, shape.kind)) needs.add(NAMES.shape_capability[shape.kind]);
  if (own(shape, "see_through")) needs.add(NAMES.see_through_capability);
  if (own(shape, "population_id")) needs.add(NAMES.populations_capability); // a shape of a population, whatever it names
  return [...needs].sort();
}

/** The shapes that draw a domain (named by their domain_id), and the kind of domain each draws. */
const SHAPE_DOMAINS = Object.freeze({ surface: "surface" });
const INTERPOLATED = ["linear", "slerp", "phase_linear"];

/** A place in a JSON document as its parts (F6 of the search, 10 December 2026; place_of): [parent, kind, key, whether its
 *  words are empty], its words written only where it is said (written). */
export const placeOf = (parent, kind, key) => [parent, kind, key, kind === "key" && (parent === null || parent[3]) && key === ""];

/** A place's words, as the walks wrote them: a key after words with a dot, a key first alone, an index in brackets. */
export function written(at) {
  const parts = [];
  for (let here = at; here !== null; here = here[0]) {
    const [parent, kind, key] = here, first = parent === null || parent[3];
    parts.push(kind === "index" ? `[${key}]` : first ? String(key) : `.${key}`);
  }
  return parts.reverse().join("");
}

/** Where a JSON value holds a path of a machine: in a string value, or in a key of an object (said at the key). Places as
 *  their parts (placeOf). */
function machinePaths(data, at = null) {
  if (Array.isArray(data)) return data.flatMap((value, k) => machinePaths(value, placeOf(at, "index", k)));
  if (isObject(data)) {
    return Object.entries(data).flatMap(([key, value]) => {
      const here = placeOf(at, "key", key);
      return [...(MACHINE.test(key) ? [here] : []), ...machinePaths(value, here)];
    });
  }
  return typeof data === "string" && MACHINE.test(data) ? [at] : [];
}

/**
 * A JSON document of a package, as it is parsed, holds no path of a machine (section 5.2): every document is read so. At
 * most NAMES.limits.places places are said of a document, and a last line says how many more there are (F6 of the
 * search, agreed by the lead on 10 December 2026; the tools' validator's json_file).
 */
export function checkMachinePaths(add, data, file) {
  const found = machinePaths(data), limit = NAMES.limits.places;
  for (const at of found.slice(0, limit)) {
    const where = written(at);
    add("machine.path", `${file} holds a path of a machine at ${where || "its top"}.`, file, where || null);
  }
  if (found.length > limit) add("machine.path", `${file} holds ${(found.length - limit).toLocaleString("en-US")} more paths of a machine, not said each (at most ${limit} are).`, file, null);
}

/**
 * A name of the namespaced form in the engine's own namespace is one the engine has registered, and is never in a
 * package whose numbers are invented (one whose manifest carries `example`). Said as name.reserved.
 */
function reserved(add, name, registered, example, what, file, field) {
  if (name.split(".")[0] !== NAMES.engine_namespace) return;
  if (example) add("name.reserved", `${file}: the ${what} ${JSON.stringify(name)} is in the engine's own namespace, and the package's numbers are invented: an example never speaks for the engine.`, file, field);
  else if (!registered.includes(name)) add("name.reserved", `${file}: the ${what} ${JSON.stringify(name)} is in the engine's own namespace, and the engine has registered no such name (${registered.join(", ")}).`, file, field);
}

/**
 * What is wrong with a taxon (an identifier of the NCBI Taxonomy), in words, or null: the lead's ruling of 9 December 2026,
 * a whole number from 1 to the whole-number limit judged by its value (83333.0 is 83333); never true or false, words or a
 * number with a fraction part. No validator looks it up. The tools' validator holds the same (taxon_wrong).
 */
export function taxonWrong(value) {
  if (!(isWhole(value) && value >= 1)) return `gives the taxon ${typeof value === "string" ? `'${value}'` : JSON.stringify(value)}: a whole number from 1 to ${NAMES.limits.whole.toLocaleString("en-US")}, never true or false, words or a number with a fraction part`;
  return null;
}

function checkVersion(add, data, file) {
  if (!(typeof data.schema_version === "string" && VERSION.test(data.schema_version))) add("manifest.version", `${file} gives the schema version ${JSON.stringify(data.schema_version)}: this reader reads 3.x.y.`, file, "schema_version");
}

/**
 * What a format this reader does not read is, in words, where it is one the contract names: of the first replay path,
 * or of an earlier revision of this contract (revisions 1.6 and 1.7, the formats @2). Else nothing.
 */
export function namedFormat(form) {
  if (NAMES.first_path_formats.includes(form)) return " That is a format of the first replay path, which this reader does not read.";
  if (NAMES.earlier_formats.includes(form)) return " That is a format of an earlier revision of the spatial replay (revision 1.6 or 1.7), which this reader no longer reads.";
  return "";
}

/** Whether a manifest is one of an earlier revision of this contract (its format @2): a package this reader no longer reads. */
export const isEarlierRevision = (data) => isObject(data) && NAMES.earlier_formats.includes(data.format);

function checkCapabilities(add, data, file) {
  for (const key of ["required_capabilities", "optional_capabilities"]) {
    const names = data[key];
    if (!(Array.isArray(names) && names.every((name) => typeof name === "string"))) {
      add(file === MANIFEST_FILE ? "manifest.field" : "view.field", `${file}: ${key} is not a list of capability names.`, file, key);
      continue;
    }
    for (const name of names) {
      // The form first: a name that is not <name>@<major> is said so, and only so.
      if (!isCapability(name)) {
        add("capability.form", `${file} names the capability ${JSON.stringify(name)} in ${key}, which is not written <name>@<major>.`, file, key);
        continue;
      }
      if (own(CAPABILITIES, name)) continue;
      if (key === "optional_capabilities") add("capability.optional", `${file} names the optional capability ${JSON.stringify(name)}, which this contract does not define: what needs it is left out.`, file, key);
      else if (NAMES.reserved_capabilities.includes(name)) add("capability.unknown", `${file} requires ${JSON.stringify(name)}, which is reserved and has no reader yet.`, file, key);
      else add("capability.unknown", `${file} requires the capability ${JSON.stringify(name)}, which this contract does not define.`, file, key);
    }
  }
}

/** The manifest. Returns its level where the runs can be read on, else null. */
export function checkManifest(add, data) {
  const file = MANIFEST_FILE;
  if (!isObject(data)) return add("manifest.field", `${file} is not a JSON object.`, file), null;
  if (data.format !== FORMATS.package) return add("manifest.format", `${file} gives the format ${JSON.stringify(data.format)}, not ${FORMATS.package}.${namedFormat(data.format)}`, file, "format"), null;
  checkVersion(add, data, file);
  if (!NAMES.levels.includes(data.level)) return add("manifest.level", `${file} gives the level ${JSON.stringify(data.level)}: it is source or play.`, file, "level"), null;
  const experiment = isObject(data.experiment) ? data.experiment : (add("manifest.field", `${file}: experiment is not an object.`, file, "experiment"), {});
  for (const key of ["id", "title", "question", "description", "status"]) {
    if (!isText(experiment[key]) || (key === "id" && !isId(experiment[key]))) add("manifest.field", `${file}: experiment.${key} is missing or is not ${key === "id" ? "an id" : "words"}.`, file, `experiment.${key}`);
  }
  if (own(experiment, "group") && !isId(experiment.group)) add("manifest.field", `${file}: experiment.group is not an id.`, file, "experiment.group");
  const judgement = ownValue(experiment, "judgement");
  if (!(isObject(judgement) && typeof judgement.judged === "boolean")) add("manifest.judgement", `${file}: experiment.judgement.judged must be true or false.`, file, "experiment.judgement");
  else if (judgement.judged) {
    // A judged experiment gives its answer, its summary (how many were judged, on what day, under what tag) and the
    // source of the judgement, each in words (the count a whole number).
    const summary = ownValue(judgement, "summary");
    if (!isText(judgement.answer)) add("manifest.judgement", `${file}: the experiment is judged and gives no answer.`, file, "experiment.judgement.answer");
    if (!(isObject(summary) && isCount(summary.count) && isText(summary.day) && isText(summary.tag))) add("manifest.judgement", `${file}: the experiment is judged and gives no summary of a count (a whole number from 0), a day and a tag.`, file, "experiment.judgement.summary");
    if (!isText(ownValue(judgement, "source"))) add("manifest.judgement", `${file}: the experiment is judged and gives no source of the judgement in words.`, file, "experiment.judgement.source");
  } else if (ownValue(judgement, "answer") != null) add("manifest.judgement", `${file}: the experiment is not judged, yet gives an answer.`, file, "experiment.judgement.answer");
  if (own(data, "example") && !(isObject(data.example) && isText(data.example.says))) add("manifest.example", `${file}: example must say in words that the numbers are invented.`, file, "example");
  if (!(Array.isArray(data.subjects) && data.subjects.every((item) => isObject(item) && isId(item.id) && isText(item.label)))) add("manifest.field", `${file}: subjects is not a list of entries, each with an id and a label.`, file, "subjects");
  else {
    // A subject's taxon, where given, by its value (revision 2.0, step 8).
    for (const [k, item] of data.subjects.entries()) {
      const wrong = own(item, "taxon") ? taxonWrong(item.taxon) : null;
      if (wrong) add("manifest.field", `${file}: the subject ${JSON.stringify(item.id)} ${wrong}.`, file, `subjects[${k}].taxon`);
    }
  }
  if (!isObject(data.provenance)) add("manifest.field", `${file}: provenance is not an object.`, file, "provenance");
  if (!NAMES.visibilities.includes(data.visibility)) add("manifest.visibility", `${file} gives the visibility ${JSON.stringify(data.visibility)}: it is public or private.`, file, "visibility");
  if (!isText(data.licence)) add("manifest.licence", `${file} states no licence.`, file, "licence");
  if (!(typeof data.created_utc === "string" && CREATED.test(data.created_utc))) add("manifest.field", `${file}: created_utc is not a time written as 2026-11-30T00:00:00Z.`, file, "created_utc");
  checkCapabilities(add, data, file);
  if (own(data, "refused") && !Array.isArray(data.refused)) add("manifest.field", `${file}: refused is not a list of refused picks.`, file, "refused");
  // Revision 2.0, step 2: the parameters a run may give, and the comparisons, each required and possibly empty.
  for (const [key, what] of [["parameters", "the parameters its runs may give"], ["comparisons", "its comparisons"]]) {
    if (!Array.isArray(ownValue(data, key))) add("manifest.field", `${file}: ${key} is not a list of ${what}, empty where there are none.`, file, key);
  }
  if (!(Array.isArray(data.runs) && data.runs.length && data.runs.every(isObject))) return add("manifest.field", `${file}: runs is not a list of at least one run.`, file, "runs"), null;
  return data.level;
}

/** One run's entry in the manifest, at a level. `ids` holds the run ids seen so far. Returns whether it can be read on. */
export function checkRunEntry(add, run, k, level, ids) {
  const at = `runs[${k}]`, mine = level === "source" ? "source_arrays" : "replay", other = level === "source" ? "replay" : "source_arrays";
  if (!(isId(run.run_id) && isId(run.case_id) && isText(run.label) && safePath(run.view) && safePath(run[mine]) && !own(run, other))) {
    return add("run.entry", `${MANIFEST_FILE}: the run at ${at} needs run_id, case_id, label, view and, at the ${level} level, ${mine} and no ${other}.`, MANIFEST_FILE, at), false;
  }
  if (ids.has(run.run_id)) return add("run.twice", `${MANIFEST_FILE}: the run id ${JSON.stringify(run.run_id)} is used twice.`, MANIFEST_FILE, at), false;
  ids.add(run.run_id);
  return true;
}

/**
 * Whether a file lies in the folder of a run's view, or under it. A view at the package's top has the top as its
 * folder: a file at the top lies in it, and a file in a folder of its own does not.
 */
const inViewFolder = (file, folder) => (folder === "" ? !file.includes("/") : file.startsWith(`${folder}/`));

/**
 * One entry of the manifest's `refused`, a pick an engine check refused: its run id, case id and file, the run id once
 * across runs and refused (`ids`, after the runs), the file outside the folder of every run's view (`folders`) and
 * named by no other entry (`files`). Returns whether its file can be read on.
 */
export function checkRefusedEntry(add, entry, k, ids, folders, files) {
  const at = `refused[${k}]`;
  if (!(isObject(entry) && isId(entry.run_id) && isId(entry.case_id) && safePath(entry.file))) return add("refused.field", `${MANIFEST_FILE}: the refused pick at ${at} needs a run_id, a case_id and a file inside the package.`, MANIFEST_FILE, at), false;
  if (ids.has(entry.run_id)) return add("run.twice", `${MANIFEST_FILE}: the run id ${JSON.stringify(entry.run_id)} of the refused pick at ${at} is used twice: a run id stands once across runs and refused.`, MANIFEST_FILE, at), false;
  ids.add(entry.run_id);
  if (folders.some((folder) => inViewFolder(entry.file, folder))) return add("refused.field", `${MANIFEST_FILE}: the refused pick ${JSON.stringify(entry.run_id)} names ${entry.file}, in the folder of a run's view: a refused pick has no view.`, MANIFEST_FILE, `${at}.file`), false;
  if (files.has(entry.file)) return add("refused.field", `${MANIFEST_FILE}: the refused pick ${JSON.stringify(entry.run_id)} names ${entry.file}, which another refused pick names.`, MANIFEST_FILE, `${at}.file`), false;
  files.add(entry.file);
  return true;
}

/** What a refused pick's file holds, once it is parsed: an object with the entry's run id, the status refused and its reason. */
export function checkRefusedFile(add, data, entry) {
  if (isObject(data) && data.run_id === entry.run_id && data.status === "refused" && isText(data.reason)) return true;
  add("refused.file", `${entry.file} is not an object with the refused pick's run id (${JSON.stringify(entry.run_id)}), the status refused and its reason in words.`, entry.file);
  return false;
}

// ---------------------------------------------------------------- parameters and comparisons (revision 2.0, step 2)

/**
 * What a parameter's value is: "flag" (true or false), "words", "number" (a finite 64-bit number), "infinite" (a number
 * of JSON that is not finite: too large for 64 bits), or null (anything else, blank words among it).
 */
export function valueKind(value) {
  if (typeof value === "boolean") return "flag";
  if (typeof value === "string") return isText(value) ? "words" : null;
  if (typeof value === "number") return Number.isFinite(value) ? "number" : "infinite";
  return null;
}

/**
 * Two parameters' values are one: of one kind and equal, numbers as 64-bit numbers (+0 and -0 are one), and two numbers
 * that are not finite where they have one sign. A value of no kind is the same as nothing.
 */
export function sameValue(a, b) {
  const kind = valueKind(a);
  if (kind === null || kind !== valueKind(b)) return false;
  if (kind === "infinite") return a > 0 === b > 0;
  return a === b;
}

/** A number, finite or not (whether it is finite is value.finite's): never true or false. */
const numeric = (value) => ["number", "infinite"].includes(valueKind(value));

/**
 * The manifest's parameters and comparisons, from the manifest alone (docs/spatial_replay_v2/COMPARISONS.md), as the
 * tools' validator holds them. `runs` and `refused` are the entries that can be read on, in the manifest's order. Returns
 * what the checks across runs read: the cases (case id -> its members, runs first, each { entry, run, parameters, at })
 * and each comparison that is an object, with the cases it names that are cases, its control, its changes and its pairs.
 */
export function checkComparisons(add, manifest, runs, refused) {
  const file = MANIFEST_FILE;
  const declared = new Map();
  for (const [k, item] of listOf(manifest, "parameters").entries()) {
    const at = `parameters[${k}]`;
    if (!(isObject(item) && isId(item.parameter_id) && isText(item.label) && isText(item.unit))) add("run.parameters", `${file}: the parameter at ${at} needs a parameter_id, a label and a unit, each in words.`, file, at);
    else if (declared.has(item.parameter_id)) add("run.parameters", `${file}: the parameter ${JSON.stringify(item.parameter_id)} is declared twice.`, file, at);
    else declared.set(item.parameter_id, item);
  }
  const cases = new Map(), members = [];
  for (const [kind, entries, list] of [["run", runs, "runs"], ["refused pick", refused, "refused"]]) {
    for (const entry of entries) {
      const at = `${list}[${manifest[list].indexOf(entry)}]`, values = ownValue(entry, "parameters");
      const member = { entry, run: kind === "run", parameters: isObject(values) ? values : null, at };
      if (member.parameters === null) add("run.parameters", `${file}: the ${kind} ${JSON.stringify(entry.run_id)} gives no parameters: an object, empty where it gives none.`, file, `${at}.parameters`);
      for (const [key, value] of Object.entries(member.parameters ?? {})) {
        if (!declared.has(key)) add("run.parameters", `${file}: the ${kind} ${JSON.stringify(entry.run_id)} gives the parameter ${JSON.stringify(key)}, which the manifest does not declare.`, file, `${at}.parameters.${key}`);
        if (valueKind(value) === "infinite") add("value.finite", `${file}: the ${kind} ${JSON.stringify(entry.run_id)} gives the parameter ${JSON.stringify(key)} a number that is not finite (too large for a 64-bit number).`, file, `${at}.parameters.${key}`);
        else if (valueKind(value) === null) add("run.parameters", `${file}: the ${kind} ${JSON.stringify(entry.run_id)} gives the parameter ${JSON.stringify(key)} a value that is not a number, words, or true or false.`, file, `${at}.parameters.${key}`);
      }
      if (own(entry, "replicate") && !isCount(entry.replicate)) add("run.parameters", `${file}: the ${kind} ${JSON.stringify(entry.run_id)} gives the replicate ${JSON.stringify(entry.replicate)}: a whole number from 0, never true or false.`, file, `${at}.replicate`);
      if (!cases.has(entry.case_id)) cases.set(entry.case_id, []);
      cases.get(entry.case_id).push(member);
      members.push(member);
    }
  }
  for (const [caseId, held] of cases) {
    const replicates = new Set();
    for (const member of held) {
      const entry = member.entry;
      if (held.length > 1 && !own(entry, "replicate")) add("run.parameters", `${file}: the case ${JSON.stringify(caseId)} has ${held.length} runs and refused picks, and ${JSON.stringify(entry.run_id)} gives no replicate.`, file, member.at);
      else if (own(entry, "replicate") && isCount(entry.replicate)) {
        if (replicates.has(entry.replicate)) add("run.parameters", `${file}: the replicate ${entry.replicate} stands twice in the case ${JSON.stringify(caseId)}.`, file, `${member.at}.replicate`);
        replicates.add(entry.replicate);
      }
      const first = held[0].parameters, given = member.parameters;
      if (member !== held[0] && first !== null && given !== null) {
        const keys = Object.keys(first), others = Object.keys(given);
        const same = keys.length === others.length && others.every((key) => own(first, key)) && keys.every((key) => sameValue(first[key], given[key]));
        if (!same) add("run.parameters", `${file}: ${JSON.stringify(entry.run_id)} does not give the parameters ${JSON.stringify(held[0].entry.run_id)} gives, and both are of the case ${JSON.stringify(caseId)}.`, file, `${member.at}.parameters`);
      }
    }
  }
  for (const [parameterId, item] of declared) {
    if (item.unit !== NAMES.no_unit && members.some((member) => member.parameters !== null && own(member.parameters, parameterId) && ["words", "flag"].includes(valueKind(member.parameters[parameterId])))) add("run.parameters", `${file}: the parameter ${JSON.stringify(parameterId)} is given words, or true or false, and its unit is ${JSON.stringify(item.unit)}, not ${JSON.stringify(NAMES.no_unit)}.`, file, "parameters");
  }
  // The value a case gives a parameter: its first run's, or its refused pick's where it has no run.
  const valueOf = (caseId, parameterId) => {
    const given = (cases.get(caseId) ?? []).find((member) => member.parameters !== null)?.parameters ?? null;
    return given !== null && own(given, parameterId) ? { has: true, value: given[parameterId] } : { has: false, value: undefined };
  };

  const found = [], named = new Set();
  for (const [k, item] of listOf(manifest, "comparisons").entries()) {
    const at = `comparisons[${k}]`;
    if (!isObject(item)) {
      add("comparison.field", `${file}: the comparison at ${at} is not an object.`, file, at);
      continue;
    }
    if (!isId(item.comparison_id) || named.has(item.comparison_id)) add("comparison.field", `${file}: the comparison at ${at} has no id of its own.`, file, `${at}.comparison_id`);
    else named.add(item.comparison_id);
    const kind = typeof item.kind === "string" && own(NAMES.comparison_kinds, item.kind) ? item.kind : null;
    if (kind === null) add("comparison.field", `${file}: the comparison at ${at} is of the kind ${JSON.stringify(item.kind)}, which is not one of ${Object.keys(NAMES.comparison_kinds).join(", ")}.`, file, `${at}.kind`);
    else {
      for (const [other, spec] of Object.entries(NAMES.comparison_kinds)) {
        for (const name of other !== kind ? spec.fields : []) if (own(item, name)) add("comparison.field", `${file}: the comparison at ${at} is a ${kind} and gives ${name}, a field of a ${other}.`, file, `${at}.${name}`);
      }
    }
    if (!(isText(item.label) && isText(item.says))) add("comparison.field", `${file}: the comparison at ${at} does not give its label and what it says, in words.`, file, at);
    if (own(item, "same_world") && typeof item.same_world !== "boolean") add("comparison.field", `${file}: the comparison at ${at} gives same_world as ${JSON.stringify(item.same_world)}: true or false.`, file, `${at}.same_world`);
    let aligned = ownValue(item, "aligned_at") ?? null;
    if (own(item, "aligned_at") && !(isObject(aligned) && isNamespaced(aligned.event_kind) && isCount(aligned.n))) {
      add("comparison.field", `${file}: the comparison at ${at} gives aligned_at as no kind of event (<namespace>.<word>) and whole number n from 0.`, file, `${at}.aligned_at`);
      aligned = null;
    }
    const listed = ownValue(item, "cases"), held = [];
    if (!Array.isArray(listed) || listed.length < 2) add("comparison.case", `${file}: the comparison at ${at} names no list of at least two cases.`, file, `${at}.cases`);
    for (const caseId of Array.isArray(listed) ? listed : []) {
      if (!isId(caseId) || held.includes(caseId)) add("comparison.case", `${file}: the comparison at ${at} names a case that is not an id, or names one twice.`, file, `${at}.cases`);
      else if (!cases.has(caseId)) add("comparison.case", `${file}: the comparison at ${at} names the case ${JSON.stringify(caseId)}, which is the case of no run and of no refused pick.`, file, `${at}.cases`);
      else held.push(caseId);
    }
    let control = null;
    const changes = [], pairs = [];
    if (kind === "control") {
      if (!isId(item.control)) add("comparison.field", `${file}: the control at ${at} names no case as its control.`, file, `${at}.control`);
      else if (!held.includes(item.control)) add("comparison.case", `${file}: the control at ${at} is ${JSON.stringify(item.control)}, which is not one of its cases.`, file, `${at}.control`);
      else control = item.control;
      if (!Array.isArray(ownValue(item, "changes"))) add("comparison.field", `${file}: the control at ${at} gives no list of changes.`, file, `${at}.changes`);
      const changed = new Set();
      for (const [j, change] of listOf(item, "changes").entries()) {
        const here = `${at}.changes[${j}]`;
        if (!(isObject(change) && isId(change.case_id) && held.includes(change.case_id) && change.case_id !== item.control && isText(change.says))) {
          add("comparison.change", `${file}: the change at ${here} does not name one of the control's cases other than its control, or does not say in words what was changed.`, file, here);
          continue;
        }
        changed.add(change.case_id);
        for (const key of ["event_ids", "track_ids"]) if (own(change, key) && !(Array.isArray(change[key]) && change[key].every(isId))) add("comparison.change", `${file}: the change at ${here} gives ${key} as no list of ids.`, file, `${here}.${key}`);
        if (own(change, "parameter_id")) {
          const parameterId = change.parameter_id;
          if (!isId(parameterId) || !declared.has(parameterId)) add("comparison.change", `${file}: the change at ${here} names the parameter ${JSON.stringify(parameterId)}, which the manifest does not declare.`, file, `${here}.parameter_id`);
          else if (control !== null) {
            const a = valueOf(change.case_id, parameterId), b = valueOf(control, parameterId);
            if (!(a.has && b.has) || sameValue(a.value, b.value)) add("comparison.change", `${file}: the change at ${here} names the parameter ${JSON.stringify(parameterId)}, and the case ${JSON.stringify(change.case_id)} and its control ${JSON.stringify(control)} do not give it two different values.`, file, `${here}.parameter_id`);
          }
        }
        changes.push({ here, change });
      }
      if (control !== null) for (const caseId of held) if (caseId !== control && !changed.has(caseId)) add("comparison.change", `${file}: the control at ${at}: its case ${JSON.stringify(caseId)} has no change.`, file, `${at}.changes`);
    }
    if (kind === "sweep") {
      const ids = ownValue(item, "parameter_ids");
      if (!(Array.isArray(ids) && NAMES.sweep_parameters.includes(ids.length) && ids.every(isId) && new Set(ids).size === ids.length)) add("comparison.field", `${file}: the sweep at ${at} gives no list of one or two parameters, each once.`, file, `${at}.parameter_ids`);
      else {
        for (const parameterId of ids) if (!declared.has(parameterId)) add("comparison.sweep", `${file}: the sweep at ${at} is over ${JSON.stringify(parameterId)}, which the manifest does not declare.`, file, `${at}.parameter_ids`);
        // Each point once in a set, keyed as sameValue compares them (F14 of the search, 10 December 2026: each held
        // against every earlier point cost its square): a finite number by its value (String(-0) is "0"), one not finite
        // by its sign.
        const points = new Set(), keyOf = (value) => (valueKind(value) === "number" ? String(value) : value > 0 ? "+inf" : "-inf");
        for (const caseId of held) {
          for (const member of cases.get(caseId)) for (const parameterId of ids) if (!numeric(ownValue(member.parameters, parameterId))) add("comparison.sweep", `${file}: the sweep at ${at}: ${JSON.stringify(member.entry.run_id)} gives no number for ${JSON.stringify(parameterId)} (true and false are none).`, file, `${member.at}.parameters`);
          const given = cases.get(caseId)[0].parameters;
          const point = ids.map((parameterId) => ownValue(given, parameterId));
          if (point.every(numeric)) {
            const key = point.map(keyOf).join("|");
            if (points.has(key)) add("comparison.sweep", `${file}: the sweep at ${at}: the case ${JSON.stringify(caseId)} gives the same point as another of its cases.`, file, `${at}.cases`);
            points.add(key);
          }
        }
      }
    }
    if (kind === "models" && !isText(item.same)) add("comparison.field", `${file}: the models at ${at} do not say in words what they were given alike (same).`, file, `${at}.same`);
    if (own(item, "pairs")) {
      const given = item.pairs;
      if (!(isObject(given) && Object.keys(given).every((key) => NAMES.pair_kinds.includes(key)))) add("comparison.pair", `${file}: the comparison at ${at} gives pairs as no object of ${NAMES.pair_kinds.join(" and ")}.`, file, `${at}.pairs`);
      else {
        for (const key of NAMES.pair_kinds) {
          if (!own(given, key)) continue;
          if (!Array.isArray(given[key])) {
            add("comparison.pair", `${file}: the comparison at ${at} gives pairs.${key} as no list.`, file, `${at}.pairs.${key}`);
            continue;
          }
          // An entity of a pair is an id, or a member's id of a population, taken by its form.
          const heldAs = key === "entities" ? isEntityId : isId;
          for (const [j, pair] of given[key].entries()) {
            const here = `${at}.pairs.${key}[${j}]`;
            if (!(isObject(pair) && Object.keys(pair).length >= 2 && Object.entries(pair).every(([caseId, value]) => held.includes(caseId) && heldAs(value)))) {
              add("comparison.pair", `${file}: the pair at ${here} does not give an id for each of at least two of the comparison's cases.`, file, here);
              continue;
            }
            pairs.push({ here, key, pair });
          }
        }
      }
    }
    found.push({ at, cases: held, aligned, control, changes, pairs });
  }
  return { cases, comparisons: found };
}

/**
 * What the comparisons say across their runs' views, as the tools' validator holds it: aligned_at, a change's events and
 * tracks, and pairs. `checked` is checkComparisons' answer; `seen` maps each run whose view was read on, by its id, to
 * { view, events }. A refused pick has no view and no events, and is held to none of these; nor is a run whose view could
 * not be read on (its problems are said with it).
 */
export function checkComparisonRuns(add, checked, seen) {
  const file = MANIFEST_FILE;
  const runsOf = (caseId) => (checked.cases.get(caseId) ?? []).filter((member) => member.run && seen.has(member.entry.run_id)).map((member) => [member.entry.run_id, seen.get(member.entry.run_id)]);
  const tracksOf = (view) => {
    const out = new Map();
    for (const track of listOf(view, "tracks")) if (isObject(track) && typeof track.track_id === "string" && !out.has(track.track_id)) out.set(track.track_id, track);
    return out;
  };
  const eventIds = (events) => new Set(events.filter((event) => isObject(event) && typeof event.event_id === "string").map((event) => event.event_id));
  const wordsOf = (track, key) => (isObject(track.quantity) ? ownValue(track.quantity, key) : undefined);
  const alike = (x, y) => typeof x === "string" && typeof y === "string" && x === y;
  // Two paired tracks are of one kind; two quantities of one unit, word for word, and one role.
  const one = (a, b) => alike(a.kind, b.kind) && (a.kind !== "quantity" || (alike(wordsOf(a, "unit"), wordsOf(b, "unit")) && alike(wordsOf(a, "role"), wordsOf(b, "role"))));
  const ids = (value) => (Array.isArray(value) && value.every(isId) ? value : []);
  for (const comparison of checked.comparisons) {
    const { at, aligned } = comparison;
    if (aligned !== null) {
      for (const caseId of comparison.cases) {
        for (const [runId, run] of runsOf(caseId)) {
          const exact = run.events.filter((event) => isObject(event) && event.kind === aligned.event_kind && isObject(event.timing) && event.timing.kind === "exact").length;
          if (exact < aligned.n + 1) add("comparison.field", `${file}: the comparison at ${at} is aligned at exact event ${aligned.n} of the kind ${JSON.stringify(aligned.event_kind)}, and the run ${JSON.stringify(runId)} has ${exact} of them.`, file, `${at}.aligned_at`);
        }
      }
    }
    for (const { here, change } of comparison.changes) {
      for (const eventId of ids(ownValue(change, "event_ids"))) {
        for (const [runId, run] of runsOf(change.case_id)) if (!eventIds(run.events).has(eventId)) add("comparison.change", `${file}: the change at ${here} names the event ${JSON.stringify(eventId)}, and the run ${JSON.stringify(runId)} of its case has none.`, file, `${here}.event_ids`);
        for (const [runId, run] of comparison.control !== null ? runsOf(comparison.control) : []) if (eventIds(run.events).has(eventId)) add("comparison.change", `${file}: the change at ${here} names the event ${JSON.stringify(eventId)}, and the run ${JSON.stringify(runId)} of the control has it too.`, file, `${here}.event_ids`);
      }
      for (const trackId of ids(ownValue(change, "track_ids"))) {
        for (const [runId, run] of runsOf(change.case_id)) if (!tracksOf(run.view).has(trackId)) add("comparison.change", `${file}: the change at ${here} names the track ${JSON.stringify(trackId)}, and the run ${JSON.stringify(runId)} of its case has none.`, file, `${here}.track_ids`);
      }
    }
    for (const { here, key, pair } of comparison.pairs) {
      const paired = [];
      for (const [caseId, given] of Object.entries(pair)) {
        for (const [runId, run] of runsOf(caseId)) {
          if (key === "tracks") {
            const track = tracksOf(run.view).get(given);
            if (track === undefined) add("comparison.pair", `${file}: the pair at ${here} gives the case ${JSON.stringify(caseId)} the track ${JSON.stringify(given)}, which its run ${JSON.stringify(runId)} does not declare.`, file, here);
            else paired.push(track);
          } else if (!listOf(run.view, "entities").some((entity) => isObject(entity) && typeof entity.id === "string" && withinIdLimit(entity.id) && entity.id === given) && !populationOf(given, declaredPopulations(run.view))) add("comparison.pair", `${file}: the pair at ${here} gives the case ${JSON.stringify(caseId)} the entity ${JSON.stringify(given)}, which its run ${JSON.stringify(runId)} does not declare.`, file, here);
        }
      }
      if (paired.slice(1).some((track) => !one(paired[0], track))) add("comparison.pair", `${file}: the pair at ${here} pairs tracks that are not of one kind, or quantities not of one unit and one role.`, file, here);
    }
  }
}

/**
 * A run's play index. Returns { arrays, sound, broken, resources }: the descriptors that can be read on (by id, own keys
 * only), the ids of those whose every chunk is located, the ids of those declared that cannot be read on (said once,
 * where they are declared), and each sound entry of `resources`, by its path; or null where the index cannot be read
 * at all. `view`, where given, is the path of the run's view, which the index's own `view` names.
 */
export function checkIndex(add, data, file, runId, view = null) {
  if (!isObject(data)) return add("index.field", `${file} is not a JSON object.`, file), null;
  if (data.format !== FORMATS.replay) return add("index.format", `${file} gives the format ${JSON.stringify(data.format)}: a play package's index is ${FORMATS.replay}.${namedFormat(data.format)}`, file, "format"), null;
  checkVersion(add, data, file);
  if (data.run_id !== runId) add("view.run", `${file} gives the run ${JSON.stringify(data.run_id)}; the manifest names it for ${JSON.stringify(runId)}.`, file, "run_id");
  if (!safePath(data.view)) add("index.field", `${file}: view is not a path to the run's view.`, file, "view");
  else if (view !== null && joinPath(folderOf(file), data.view) !== view) add("index.field", `${file}: view names ${joinPath(folderOf(file), data.view)}, and the run's view is ${view}.`, file, "view");
  if (!isObject(data.arrays) || !isObject(data.resources)) return add("index.field", `${file}: arrays and resources are objects, keyed by array id and by path.`, file), null;
  // Every entry of `resources`, named by a chunk or not: a path inside the package, a whole length, a digest.
  const resources = new Map();
  for (const [name, entry] of Object.entries(data.resources)) {
    if (!safePath(name)) add("path.form", `${file}: the resource ${JSON.stringify(name)} is not a path inside the package.`, file, `resources.${name}`);
    else if (!(isObject(entry) && isCount(entry.byte_length) && isDigest(entry.sha256))) add("resource.entry", `${file}: the resource ${name} does not give a whole length (byte_length) and a SHA-256.`, file, `resources.${name}`);
    else resources.set(name, { byte_length: entry.byte_length, sha256: entry.sha256 });
  }
  const arrays = Object.create(null), sound = new Set(), broken = new Set();
  // The arrays whose descriptor gives bricks, whatever it gives: they need array_bricks@1 (revision 2.0, step 4).
  const bricked = Object.values(data.arrays).filter((d) => isObject(d) && own(d, "bricks")).length;
  for (const [key, d] of Object.entries(data.arrays)) {
    broken.add(key); // until it is read on
    // An array's id is at most NAMES.limits.id characters, of any words (D1 of the lead's review of the combined head, 11
    // December 2026: an id of a megabyte was written into the place and the sentence of each problem of its 4,000 chunks,
    // maps or shared bytes): past it the array is refused once, its id not written, before any loop over them.
    if (!withinIdLimit(key)) {
      add("array.descriptor", `${file}: an array's id is ${codePoints(key).toLocaleString("en-US")} characters long: an id has at most ${NAMES.limits.id}.`, file, "arrays");
      continue;
    }
    const field = `arrays.${key}`;
    const shape = isObject(d) ? d.shape : null, axes = isObject(d) ? d.axes : null;
    let ok = isObject(d) && d.array_id === key && typeof d.dtype === "string" && own(DTYPES, d.dtype) && d.byte_order === NAMES.byte_order && d.order === NAMES.array_order;
    ok = ok && Array.isArray(shape) && shape.length > 0 && shape.every(isCount);
    ok = ok && Array.isArray(axes) && axes.length === shape.length && axes.every(isText) && new Set(axes).size === axes.length;
    ok = ok && (!own(d, "index_maps") || isObject(d.index_maps)) && Array.isArray(d.chunks) && d.chunks.every(isObject);
    if (!ok) {
      add("array.descriptor", `${file}: the array ${JSON.stringify(key)} does not give its own id, a known dtype, little-endian C order, a shape and as many named axes, with its chunks.`, file, field);
      continue;
    }
    // F2 of the search (agreed by the lead on 10 December 2026): an array has at most NAMES.limits.axes axes, held before
    // any product of its shape is taken.
    if (shape.length > NAMES.limits.axes) {
      add("array.descriptor", `${file}: the array ${JSON.stringify(key)} has ${shape.length} axes: an array has at most ${NAMES.limits.axes}.`, file, `${field}.shape`);
      continue;
    }
    // Bricks are a field's on a grid (revision 2.0, step 6), cut by the packager: an array whose axes are not a grid's is
    // said once, here, and not read on; one that may give them is held to their layout (checkBricked).
    if (own(d, "bricks") || d.chunks.some((chunk) => own(chunk, "brick"))) {
      const layout = brickedShape(axes, shape);
      if (layout === null) {
        add("chunk.brick", `${file}: the array ${JSON.stringify(key)} ${BRICKS_NOT_GRID}.`, file, field);
        continue;
      }
      const good = checkBricked(add, file, key, d, layout, resources);
      if (good === null) continue;
      arrays[key] = d;
      broken.delete(key);
      if (good) sound.add(key);
      continue;
    }
    let good = mapsSound(add, file, key, d, axes, shape);
    let rows = 0, covered = true;
    const row = rowBytes(d.dtype, shape);
    for (const [k, chunk] of d.chunks.entries()) {
      const at = `${field}.chunks[${k}]`;
      if (!(isWhole(chunk.row_start) && isWhole(chunk.row_count) && chunk.row_start === rows && chunk.row_count > 0)) {
        add("chunk.rows", `${file}: chunk ${k} of ${JSON.stringify(key)} starts at row ${JSON.stringify(chunk.row_start)} with ${JSON.stringify(chunk.row_count)} rows, where row ${rows} comes next.`, file, at);
        covered = false;
        break;
      }
      rows += chunk.row_count;
      if (!(!own(chunk, "source") && typeof chunk.resource === "string" && isCount(chunk.byte_offset) && isCount(chunk.byte_length))) {
        add("chunk.source", `${file}: a chunk of ${JSON.stringify(key)} does not locate its bytes as a play package does.`, file, at);
        good = false;
        continue;
      }
      if (!safePath(chunk.resource)) {
        add("path.form", `${file}: ${JSON.stringify(chunk.resource)} is not a path inside the package.`, file, at);
        good = false;
        continue;
      }
      const entry = resources.get(chunk.resource);
      if (!entry) {
        add("resource.entry", `${file}: ${chunk.resource} is not in resources with its length and SHA-256.`, file, `resources.${chunk.resource}`);
        good = false;
        continue;
      }
      if (chunk.byte_offset + chunk.byte_length > entry.byte_length) {
        add("chunk.bounds", `${file}: a chunk of ${JSON.stringify(key)} ends at byte ${chunk.byte_offset + chunk.byte_length} of ${chunk.resource}, which is ${entry.byte_length} bytes.`, file, at);
        good = false;
        continue;
      }
      if (chunk.byte_length !== chunk.row_count * row) {
        add("chunk.length", `${file}: chunk ${k} of ${JSON.stringify(key)} is ${chunk.byte_length} bytes for ${chunk.row_count} rows of ${row} bytes.`, file, at);
        good = false;
      }
    }
    if (!covered) continue;
    if (rows !== shape[0]) {
      add("chunk.rows", `${file}: the chunks of ${JSON.stringify(key)} hold ${rows} rows and its shape says ${shape[0]}.`, file, field);
      continue;
    }
    arrays[key] = d;
    broken.delete(key);
    if (good) sound.add(key);
  }
  sharedBytes(add, file, arrays, sound, broken);
  return { arrays, sound, broken, resources, count: Object.keys(data.arrays).length, bricked, file };
}

/**
 * No chunk shares bytes of a data file with another, of its array or of another (F3 of the search, agreed by the lead on
 * 10 December 2026; the tools' validator's shared_bytes): from the descriptors, before any byte is read, every chunk
 * whose bytes overlap another's is chunk.bounds, and its array is not read on. Every such chunk is said, both of each
 * pair (the one that begins before the furthest end so far, and the one that holds it), so no order of the arrays
 * decides which (A2 of the bounds round's search); a play chunk's bytes are its span as they are read, whatever else it
 * gives (B1). A chunk of no bytes shares none.
 */
function sharedBytes(add, file, arrays, sound, broken) {
  const spans = [], shares = new Map(); // shares: "array\nchunk" -> what is said of it
  for (const [key, d] of Object.entries(arrays)) {
    d.chunks.forEach((chunk, k) => {
      if (isObject(chunk) && typeof chunk.resource === "string" && isCount(chunk.byte_offset) && isCount(chunk.byte_length) && chunk.byte_length > 0) spans.push([chunk.resource, chunk.byte_offset, chunk.byte_offset + chunk.byte_length, key, k]);
    });
  }
  const before = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
  spans.sort((a, b) => before(a[0], b[0]) || a[1] - b[1] || a[2] - b[2]);
  const reach = new Map(); // resource -> [the furthest end so far, the chunk that holds it, its start]
  const said = (at, resource, from) => {
    if (!shares.has(at)) shares.set(at, `shares bytes of ${resource} with another chunk (from byte ${from.toLocaleString("en-US")})`);
  };
  for (const [resource, start, end, key, k] of spans) {
    const [furthest, holder, began] = reach.get(resource) ?? [0, null, 0];
    if (start < furthest) {
      said(`${key}\n${k}`, resource, start);
      said(holder, resource, began);
    }
    if (end > furthest) reach.set(resource, [end, `${key}\n${k}`, start]);
  }
  for (const [key, d] of Object.entries(arrays)) {
    let any = false;
    d.chunks.forEach((_, k) => {
      if (!shares.has(`${key}\n${k}`)) return;
      any = true;
      add("chunk.bounds", `${file}: chunk ${k} of ${JSON.stringify(key)} ${shares.get(`${key}\n${k}`)}.`, file, `arrays.${key}.chunks[${k}]`);
    });
    if (!any) continue;
    delete arrays[key];
    sound.delete(key);
    broken.add(key);
  }
}

// What is said of an array that gives bricks where none may (revision 2.0, step 6), or of a map of its entity axis (step 4).
const BRICKS_NOT_GRID = "gives bricks (or a chunk of it a brick), and its axes are not the z, y and x of a grid, after its samples where it has them and before its members where it has them: only a field's values and masks, each level's and a grid's present mask give bricks";
const NO_ENTITY_MAP = "maps its entity axis (index_maps.entity), which revision 2.0 removed: a place along an entity axis is the track's own entity_ids, in order";
// O29 (the lead, 10 December 2026): a sample axis is not mapped (rule 14), with no exception (NO_SAMPLE_MAP).
const NO_SAMPLE_MAP = "maps its sample axis (index_maps.sample): rule 14 maps a component axis and a curve's points, and no other axis";

/** Whether an array's maps are the contract's (said where not): no map of an entity axis, and one id for each place along an axis it maps, each in words, no two the same. */
function mapsSound(add, file, key, d, axes, shape) {
  let good = true;
  const field = `arrays.${key}`;
  // Each axis's first place, looked up once (F12 of the search, 10 December 2026: includes and indexOf for each map made
  // many maps over many axes cost their product), as maps_sound looks it up.
  const places = new Map();
  axes.forEach((name, at) => {
    if (typeof name === "string" && !places.has(name)) places.set(name, at);
  });
  for (const [axis, ids] of Object.entries(own(d, "index_maps") ? d.index_maps : {})) {
    // Revision 2.0 removed the map of an entity axis (POPULATIONS.md, answer 12): a track names its entities once. The
    // array is not read on, as one whose map is wrong is not.
    if (axis === "entity") {
      add("array.descriptor", `${file}: the array ${JSON.stringify(key)} ${NO_ENTITY_MAP}.`, file, `${field}.index_maps.entity`);
      good = false;
      continue;
    }
    // O29 (the lead, 10 December 2026): a map of a sample axis is refused, where it was passed over.
    if (axis === "sample") {
      add("array.descriptor", `${file}: the array ${JSON.stringify(key)} ${NO_SAMPLE_MAP}.`, file, `${field}.index_maps.sample`);
      good = false;
      continue;
    }
    // One id for each place along the axis, each in words, no two the same.
    if (!places.has(axis) || !Array.isArray(ids) || ids.length !== shape[places.get(axis)] || !ids.every(isText) || new Set(ids).size !== ids.length) {
      add("array.descriptor", `${file}: the array ${JSON.stringify(key)} maps its axis ${JSON.stringify(axis)} to a list that is not one id for each place.`, file, `${field}.index_maps.${axis}`);
      good = false;
    }
  }
  return good;
}

/**
 * The layout of an array that may give bricks, from its axes and its shape, or null where its axes are not a grid's:
 * [sample,] z, y, x [, member]. { rows, grid, per }: its rows along the axes before the grid's (its samples, or one row
 * for a static array), the cells along z, y and x, and the numbers of one cell. The tools' validator holds the same
 * (bricked_shape).
 */
export function brickedShape(axes, shape) {
  const lead = axes[0] === "sample" ? 1 : 0, tail = axes.slice(lead + 3);
  if (axes.slice(lead, lead + 3).join(",") !== NAMES.grid_axes.join(",") || !(tail.length === 0 || (tail.length === 1 && tail[0] === MEMBER_AXIS))) return null;
  return { rows: lead ? shape[0] : 1, grid: shape.slice(lead, lead + 3), per: tail.length ? shape[shape.length - 1] : 1 };
}

/**
 * An array cut into bricks (array_bricks@1, revision 2.0, step 6), held to its layout as the tools' validator holds it
 * (Index.bricked): its maps as any array's, its bricks and its chunks' rows, bricks and bytes (bricksWrong: chunk.rows
 * where a chunk's rows do not follow on as its run's, chunk.length where its bytes are not its rows times its brick's
 * cells, chunk.brick for every other fault), one brick of one row at most the limit of a brick (chunk.brick), and each
 * chunk's place in its data file. Returns whether every chunk is located, or null where it cannot be read on.
 */
function checkBricked(add, file, key, d, layout, resources) {
  const field = `arrays.${key}`;
  let good = mapsSound(add, file, key, d, d.axes, d.shape);
  const cell = DTYPES[d.dtype] * layout.per;
  const wrong = bricksWrong(layout.rows, layout.grid, d.bricks, cell, d.chunks);
  if (wrong) {
    add(wrong[0] === "rows" ? "chunk.rows" : wrong[0] === "bytes" ? "chunk.length" : "chunk.brick", `${file}: the array ${JSON.stringify(key)} is cut into bricks, and ${wrong[1]}.`, file, field);
    return null;
  }
  if (d.bricks.reduce((product, n) => product * n, 1) * cell > NAMES.grid_limits.brick) {
    add("chunk.brick", `${file}: the array ${JSON.stringify(key)} is cut into bricks of ${JSON.stringify(d.bricks)} cells of ${cell} bytes, over ${NAMES.grid_limits.brick.toLocaleString("en-US")} bytes a brick.`, file, `${field}.bricks`);
    return null;
  }
  for (const [k, chunk] of d.chunks.entries()) {
    const at = `${field}.chunks[${k}]`;
    if (!(!own(chunk, "source") && typeof chunk.resource === "string" && isCount(chunk.byte_offset) && isCount(chunk.byte_length))) {
      add("chunk.source", `${file}: a chunk of ${JSON.stringify(key)} does not locate its bytes as a play package does.`, file, at);
      good = false;
      continue;
    }
    if (!safePath(chunk.resource)) {
      add("path.form", `${file}: ${JSON.stringify(chunk.resource)} is not a path inside the package.`, file, at);
      good = false;
      continue;
    }
    const entry = resources.get(chunk.resource);
    if (!entry) {
      add("resource.entry", `${file}: ${chunk.resource} is not in resources with its length and SHA-256.`, file, `resources.${chunk.resource}`);
      good = false;
      continue;
    }
    if (chunk.byte_offset + chunk.byte_length > entry.byte_length) {
      add("chunk.bounds", `${file}: a chunk of ${JSON.stringify(key)} ends at byte ${chunk.byte_offset + chunk.byte_length} of ${chunk.resource}, which is ${entry.byte_length} bytes.`, file, at);
      good = false;
    }
  }
  return good;
}

// ---- each chunk's least and most (revision 2.0, step 4: docs/spatial_replay_v2/FIELDS.md, "Storage")

/**
 * Whether the array a track names under `role` gives each chunk's least and most ("Which arrays give them"): a
 * quantity's values that are numbers, with or without members, wherever they lie, as the kind's table (TRACKS) has
 * them: float64 or float32. Never a category's, a vector's, a mask, a time, a static array of a domain, or an array of
 * geometry. The tools' validator holds the same (gives_range).
 */
export const givesRange = (track, role) => {
  if (isObject(track) && track.kind === "field") return role === "value";
  if (isObject(track) && track.kind === "exchange") return role === "amount"; // an exchange's amounts (answer 4), never its cells
  return isObject(track) && track.kind === "quantity" && role === "value" && TRACKS.quantity(track).arrays.value.dtypes.includes("float32");
};

/**
 * The least and the most of the values read in rows [start, start + count) of an array over [row, place, per] (flat,
 * in C order), with its mask over [row, place] (null: every value is read), compared as numbers: [low, high], or null
 * where no value of those rows is read. With members (`per` above 1), over the whole chunk.
 */
export function leastMost(values, mask, start, count, places, per) {
  let low = null, high = null;
  for (let row = start; row < start + count; row += 1) {
    for (let place = 0; place < places; place += 1) {
      if (mask && !mask[row * places + place]) continue;
      const first = (row * places + place) * per;
      for (let n = first; n < first + per; n += 1) {
        const value = values[n];
        if (low === null || value < low) low = value;
        if (high === null || value > high) high = value;
      }
    }
  }
  return low === null ? null : [low, high];
}

/** A chunk's least and most where it gives both as numbers; else null. */
export const statedRange = (chunk) => (NAMES.range_keys.every((name) => own(chunk, name) && isNumber(chunk[name])) ? NAMES.range_keys.map((name) => chunk[name]) : null);

/**
 * What is wrong with each chunk's least and most of an array a scale is read from, its rows read whole (`values`, with
 * the mask of its entry or null): [[k, words], ...]. Both, where any of its values is read, as those values' least and
 * most compared as numbers (-0 and 0 are equal); neither where none is. A chunk whose keys are not both numbers is said
 * where the array is named (checkRanges), and not here; nothing is held where the mask does not fit the values. The
 * tools' validator holds the same (check_range).
 */
export function rangesWrong(d, values, mask) {
  const rows = d.shape[0], places = d.shape.length > 1 ? d.shape[1] : 0, per = d.shape.slice(2).reduce((product, n) => product * n, 1), out = [];
  if (places === 0 || per === 0 || (mask && mask.length !== rows * places)) return out;
  for (const [k, chunk] of d.chunks.entries()) {
    const given = NAMES.range_keys.some((name) => own(chunk, name)), stated = statedRange(chunk);
    if (given && !stated) continue;
    const found = leastMost(values, mask, chunk.row_start, chunk.row_count, places, per);
    if (found === null ? stated === null : stated !== null && found[0] === stated[0] && found[1] === stated[1]) continue;
    out.push([k, found === null ? "gives a least and a most, and no value of its rows is read: it gives neither" : `${stated ? `gives ${stated[0]} to ${stated[1]}` : "gives none"}, and its values read run from ${found[0]} to ${found[1]}`]);
  }
  return out;
}

/**
 * The least and most of each chunk of every array a place of the view names (`used`): on an array a scale is read from
 * (`ranged`), both or neither, each a number; on any other, neither. That they are the least and the most of the
 * values read is held where the rows are read (rangesWrong). An array that nothing names is not held, as its time
 * bounds are not. The tools' validator holds the same (check_ranges).
 */
function checkRanges(add, index, used, ranged) {
  for (const key of used.keys()) {
    const d = index.arrays[key];
    for (const [k, chunk] of (d ? d.chunks : []).entries()) {
      const given = NAMES.range_keys.filter((name) => own(chunk, name)), at = `arrays.${key}.chunks[${k}]`;
      if (!given.length) continue;
      if (!ranged.has(key)) add("chunk.range", `${index.file}: chunk ${k} of ${JSON.stringify(key)} gives ${given.join(" and ")}, and no scale is read from it: neither.`, index.file, at);
      else if (!statedRange(chunk)) add("chunk.range", `${index.file}: chunk ${k} of ${JSON.stringify(key)} gives one of value_min and value_max alone, or one that is not a number.`, index.file, at);
    }
  }
}

// ---- bricks, for step 6's grid

/**
 * What is wrong with the layout of an array cut into bricks (docs/spatial_replay_v2/FIELDS.md, "Storage"), as
 * [what, words], or null. `rows`: its rows along axis zero; `grid`: the cells along each axis it bricks; `bricks`: its
 * descriptor's, a whole number of at least 1 for each of them (what: "bricks"); `cellBytes`: the bytes of one cell (its
 * dtype's, times what is whole in every brick, such as a quantity's members); `chunks`: its chunks, each an object with
 * row_start, row_count, brick and byte_length. The chunks take the rows in runs that follow on from row 0 to `rows`
 * ("rows"), each run every brick once in C order, the last axis fastest, each chunk of the run giving the run's rows; a
 * brick is a whole number within the grid for each axis ("outside"), stands once in its run ("twice"), and none is
 * left out ("missing"); a chunk holds row_count times its brick's cells times cellBytes, a brick at the grid's high
 * edge only the cells there are, nothing padded ("bytes"). No array of revision 2.0's step 4 gives bricks: step 6's
 * validators call this for a field's arrays. The tools' validator gives the same (bricks_wrong).
 */
/** The places of a grid's bricks in C order, the last axis fastest, one at a time: no list of them is made. */
function* brickOrder(counts) {
  if (counts.some((n) => n < 1)) return;
  const place = counts.map(() => 0);
  for (;;) {
    yield [...place];
    let a = counts.length - 1;
    while (a >= 0 && (place[a] += 1) === counts[a]) place[a--] = 0;
    if (a < 0) return;
  }
}

export function bricksWrong(rows, grid, bricks, cellBytes, chunks) {
  if (!(Array.isArray(bricks) && bricks.length === grid.length && bricks.every((b) => isWhole(b) && b >= 1))) return ["bricks", `its bricks are not a whole number from 1 for each of ${grid.length} axes`];
  const counts = brickCounts(grid, bricks), each = counts.reduce((product, n) => product * n, 1);
  // A run of rows holds every brick once: more bricks than chunks leaves one out (and they are not listed, however many
  // the grid's numbers make). The tools' validator holds the same. A run's bricks are made as it is read (brickOrder),
  // never all of them at once: B2 of the lead's review, an array of no rows built every brick of its grid.
  if (rows >= 1 && each > chunks.length) return ["missing", `its ${chunks.length} chunks cannot hold the ${each} bricks of a run`];
  let row = 0, k = 0;
  while (row < rows) {
    if (k >= chunks.length) return ["missing", `its chunks end at row ${row}, and it has ${rows} rows`];
    const start = chunks[k].row_start, count = chunks[k].row_count;
    if (!(isWhole(start) && isWhole(count) && start === row && count >= 1 && count <= rows - row)) return ["rows", `chunk ${k} starts at row ${JSON.stringify(start)} with ${JSON.stringify(count)} rows, at row ${row}`];
    const seen = new Set();
    for (const wanted of brickOrder(counts)) {
      if (k >= chunks.length) return ["missing", `the run of rows from ${row} ends before its brick ${JSON.stringify(wanted)}`];
      const chunk = chunks[k], brick = chunk.brick;
      if (!(Array.isArray(brick) && brick.length === grid.length && brick.every(isWhole))) return ["outside", `chunk ${k} gives the brick ${JSON.stringify(brick)}, no place of ${JSON.stringify(counts)}`];
      if (brick.some((n, a) => n < 0 || n >= counts[a])) return ["outside", `chunk ${k} gives the brick ${JSON.stringify(brick)}, outside the grid's ${JSON.stringify(counts)}`];
      if (seen.has(brick.join(","))) return ["twice", `chunk ${k} gives the brick ${JSON.stringify(brick)} twice in the run from row ${row}`];
      if (brick.join(",") !== wanted.join(",")) return ["missing", `chunk ${k} gives the brick ${JSON.stringify(brick)}, and ${JSON.stringify(wanted)} is next`];
      if (!(isWhole(chunk.row_start) && isWhole(chunk.row_count) && chunk.row_start === start && chunk.row_count === count)) return ["rows", `chunk ${k} does not give its run's rows, ${count} from row ${start}`];
      const held = count * brickExtent(grid, bricks, brick).reduce((product, n) => product * n, 1) * cellBytes;
      if (!(isWhole(chunk.byte_length) && chunk.byte_length === held)) return ["bytes", `chunk ${k} is ${JSON.stringify(chunk.byte_length)} bytes, its cells ${held}`];
      seen.add(brick.join(","));
      k += 1;
    }
    row += count;
  }
  if (k !== chunks.length) return ["rows", `chunk ${k} lies past the last of its ${rows} rows`];
  return null;
}

function unit(add, values, n, file, field, what) {
  if (!(Array.isArray(values) && values.length === n && values.every(isNumber))) return add("view.field", `${file}: ${what} is not ${n} numbers.`, file, field), false;
  const length = norm(values);
  if (Math.abs(length - 1) > NAMES.unit_norm_bound.json) return add("unit.norm", `${file}: ${what} has the norm ${length}, further from 1 than ${NAMES.unit_norm_bound.json}.`, file, field), false;
  return true;
}

function rigid(add, value, file, field, what) {
  if (!(isObject(value) && Array.isArray(value.position) && value.position.length === 3 && value.position.every(isNumber))) return add("view.field", `${file}: ${what} does not give a position of three numbers.`, file, field), false;
  return unit(add, value.orientation, 4, file, `${field}.orientation`, `the orientation of ${what}`);
}

/** A pose track's frame_ids where they name one frame for each of its entities, each once; else null. */
function poseFrames(track) {
  const frames = track?.frame_ids, ids = track?.entity_ids;
  return Array.isArray(frames) && Array.isArray(ids) && frames.length === ids.length && frames.length > 0 && frames.every(isId) && new Set(frames).size === frames.length ? frames : null;
}

function origin(add, value, file, field) {
  if (!(isObject(value) && NAMES.origins.includes(value.kind))) add("origin.kind", `${file}: the origin at ${field} is not one of ${NAMES.origins.join(", ")}.`, file, field);
}

/** What is wrong with one entry of a view's detail, in words; null where nothing is. A play package may state a
 *  reduction of the packaging (stage "packaging"); the tools' validator refuses one in a source package. */
function detailEntry(entry, name, seen) {
  const named = NAMES.detail[name], applies = isObject(entry) ? entry.applies_to : null;
  if (!isObject(entry)) return "is not an object";
  if (!isId(entry.id)) return "has no id of the contract's form";
  if (seen.has(entry.id)) return `gives the id ${JSON.stringify(entry.id)}, which another entry of the view's detail has`;
  const listed = isObject(applies) && Object.keys(applies).length > 0 && Object.keys(applies).every((key) => NAMES.detail_applies.includes(key)) && Object.values(applies).every((names) => Array.isArray(names) && names.length > 0 && names.every((item) => typeof item === "string"));
  if (applies !== "run" && !listed) return `applies to neither "run" nor an object of ${NAMES.detail_applies.join(", ")} (one or more, and no other), each a list of ids`;
  if (!isText(entry.says)) return "does not say in words what it declares";
  for (const key of named.words) if (own(entry, key) && !isText(entry[key])) return `gives ${key} that is not words`;
  for (const key of named.lists) if (own(entry, key) && !(Array.isArray(entry[key]) && entry[key].every(isText))) return `gives ${key} that is not a list of words`;
  for (const key of named.flags) if (own(entry, key) && typeof entry[key] !== "boolean") return `gives ${key} that is not true or false`;
  // Revision 2.0, step 8: what models a part is a physical approximation's alone.
  const stray = name === "physical_approximation" ? undefined : NAMES.detail_physical_only.find((key) => own(entry, key));
  if (stray) return `gives ${stray}, which only a physical approximation gives`;
  if (own(entry, "stage")) {
    if (name !== "recording_reduction") return "gives a stage, which only a recording reduction has";
    if (!NAMES.detail_stages.includes(entry.stage)) return `gives the stage ${JSON.stringify(entry.stage)}, which is not one of ${NAMES.detail_stages.join(", ")}`;
  }
  return null;
}

const PIECE = new RegExp(NAMES.piece_pattern);
const show = (value) => (typeof value === "string" ? `'${value}'` : JSON.stringify(value));

/**
 * An entry's pieces (MODELLED_PARTS.md, answers 1 to 3): a list, not empty, each an object of id and role and nothing more,
 * its id of the piece's form and once in the entry, its role one of the four; in a package that carries example none in
 * the engine's namespace (rule 12, name.reserved). No piece is looked up. [words, the field] where it is wrong
 * (detail.field), or null. The tools' validator holds the same (pieces_wrong).
 */
function piecesWrong(add, entry, at, file, example) {
  const pieces = entry.pieces, seen = new Set();
  if (!(Array.isArray(pieces) && pieces.length)) return ["gives pieces that are not a list of one or more", "pieces"];
  for (const [p, piece] of pieces.entries()) {
    const where = `pieces[${p}]`;
    if (!(isObject(piece) && Object.keys(piece).length === NAMES.piece_keys.length && NAMES.piece_keys.every((key) => own(piece, key)))) return [`gives a piece at ${where} that is not an object of ${NAMES.piece_keys.join(" and ")} and nothing more`, where];
    const named = piece.id;
    if (!(typeof named === "string" && PIECE.test(named))) return [`gives a piece whose id ${show(named)} is not words joined by dots (each but the last [a-z][a-z0-9_]*, the last [a-z][A-Za-z0-9_]*, two at least), then @ and a whole number from 0 with no leading zero`, `${where}.id`];
    if (!NAMES.piece_roles.includes(piece.role)) return [`gives the piece ${show(named)} the role ${show(piece.role)}: one of ${NAMES.piece_roles.join(", ")}`, `${where}.role`];
    if (seen.has(named)) return [`names the piece ${show(named)} twice`, `${where}.id`];
    seen.add(named);
    if (example && named.split(".")[0] === NAMES.engine_namespace) add("name.reserved", `${file}: the entry ${show(entry.id)} names the piece ${show(named)}, in the engine's own namespace, and the package's numbers are invented: an example never speaks for the engine.`, file, `${at}.${where}.id`);
  }
  return null;
}

/**
 * An entry's numbers as it ran (MODELLED_PARTS.md, answer 4): a list, not empty, each an object of parameter_id, value and
 * source and nothing more (detail.field); the parameter declared by the manifest and its value of a kind a run's parameter
 * may have, under the codes a run's parameter gives (run.parameters, value.finite); once in the entry, its source in words
 * (detail.field); where the run gives it too, the two equal, the kind judged before the value (sameValue; detail.field).
 * The tools' validator holds the same (parameters_held).
 */
function parametersHeld(add, entry, at, file, known) {
  const values = entry.parameters, seen = new Set(), name = show(entry.id);
  if (!(Array.isArray(values) && values.length)) return add("detail.field", `${file}: the entry ${name} gives parameters that are not a list of one or more.`, file, `${at}.parameters`);
  for (const [p, item] of values.entries()) {
    const where = `${at}.parameters[${p}]`, keys = NAMES.detail_parameter_keys;
    if (!(isObject(item) && Object.keys(item).length === keys.length && keys.every((key) => own(item, key)))) {
      add("detail.field", `${file}: the entry ${name} gives a parameter that is not an object of ${keys.join(", ")} and nothing more.`, file, where);
      continue;
    }
    const named = item.parameter_id, value = item.value;
    if (!(typeof named === "string" && known.declared.has(named))) {
      add("run.parameters", `${file}: the entry ${name} gives the parameter ${show(named)}, which the manifest does not declare.`, file, `${where}.parameter_id`);
      continue;
    }
    if (seen.has(named)) {
      add("detail.field", `${file}: the entry ${name} gives the parameter ${show(named)} twice.`, file, `${where}.parameter_id`);
      continue;
    }
    seen.add(named);
    const kind = valueKind(value);
    if (kind === "infinite") {
      add("value.finite", `${file}: the entry ${name} gives the parameter ${show(named)} a number that is not finite.`, file, `${where}.value`);
      continue;
    }
    if (kind === null) {
      add("run.parameters", `${file}: the entry ${name} gives the parameter ${show(named)} a value that is not a number, words, or true or false.`, file, `${where}.value`);
      continue;
    }
    if (!isText(item.source)) add("detail.field", `${file}: the entry ${name} gives the parameter ${show(named)} no source in words.`, file, `${where}.source`);
    const theirs = isObject(known.given) ? ownValue(known.given, named) : undefined;
    if (theirs !== undefined && ["flag", "words", "number"].includes(valueKind(theirs)) && !sameValue(theirs, value)) add("detail.field", `${file}: the entry ${name} gives the parameter ${show(named)} the value ${JSON.stringify(value)}, and its run gives ${JSON.stringify(theirs)}: one value, of one kind (true is not 1, false is not 0).`, file, `${where}.value`);
  }
}

/**
 * What a component reads and what it sets (MODELLED_PARTS.md, answer 9): where given, an object of one or both of its keys
 * and no other; each list not empty, of ids each once, each a track or a field the view declares, or a kind of event in an
 * event's form (rule 12 holds for one in cells). Nothing else. detail.field. The tools' validator holds the same
 * (flows_held).
 */
function flowsHeld(add, entry, at, file, known) {
  const name = show(entry.id);
  for (const [key, keys] of [["reads", NAMES.reads_keys], ["sets", NAMES.sets_keys]]) {
    if (!own(entry, key)) continue;
    const given = entry[key];
    if (!(isObject(given) && Object.keys(given).length > 0 && Object.keys(given).every((part) => keys.includes(part)))) {
      add("detail.field", `${file}: the entry ${name} gives ${key} that is not an object of one or both of ${keys.join(" and ")}, and no other.`, file, `${at}.${key}`);
      continue;
    }
    for (const [part, items] of Object.entries(given)) {
      const where = `${at}.${key}.${part}`;
      if (!(Array.isArray(items) && items.length > 0 && items.every((item) => typeof item === "string") && new Set(items).size === items.length)) {
        add("detail.field", `${file}: the entry ${name} gives ${key}.${part} that is not a list, not empty, of ids each once.`, file, where);
        continue;
      }
      if (part === "event_kinds") {
        const bad = items.find((item) => !isNamespaced(item));
        if (bad !== undefined) {
          add("detail.field", `${file}: the entry ${name} sets the kind of event ${show(bad)}, which is not written <namespace>.<word>.`, file, where);
          continue;
        }
        for (const item of items) reserved(add, item, NAMES.cells_event_kinds, known.example, "kind of event", file, where);
        continue;
      }
      const [pool, what] = part === "tracks" ? [known.tracks, "track"] : [known.fields, "field"];
      const stray = items.find((item) => !pool.has(item));
      if (stray !== undefined) add("detail.field", `${file}: the entry ${name} names in ${key}.${part} the ${what} ${show(stray)}, which the view does not declare.`, file, where);
    }
  }
}

/**
 * A view's three declarations of detail (section 10.3): each entry's form, what it applies to among the view's own
 * tracks, entities and shapes, and a physical approximation wherever a track is simulated or reconstructed. Revision 2.0,
 * step 8 (MODELLED_PARTS.md): a physical approximation's pieces, its numbers as it ran (against the manifest's declared
 * parameters, `declared`, and the run's own, `given`), and what a component reads and sets.
 */
function checkDetail(add, view, file, { example = false, declared: params = new Set(), given = null } = {}) {
  const detail = view.detail, names = Object.keys(NAMES.detail);
  if (!isObject(detail)) return; // a required section, said with the others
  if (Object.keys(detail).length !== names.length || !names.every((name) => Array.isArray(detail[name]))) return add("detail.field", `${file}: detail holds exactly the three lists ${names.join(", ")}, each a list (it may be empty).`, file, "detail");
  const listed = (section, key) => new Set(Array.isArray(view[section]) ? view[section].filter(isObject).map((item) => item[key]) : []);
  const declared = { tracks: listed("tracks", "track_id"), entities: listed("entities", "id"), representations: listed("representations", "representation_id") };
  const words = { tracks: "track", entities: "entity", representations: "shape" };
  const seen = new Set(), populations = declaredPopulations(view);
  const known = { tracks: declared.tracks, fields: listed("fields", "field_id"), example, declared: params, given };
  for (const name of names) {
    for (const [k, entry] of detail[name].entries()) {
      const at = `detail.${name}[${k}]`, wrong = detailEntry(entry, name, seen);
      if (wrong) {
        add("detail.field", `${file}: the entry at ${at} ${wrong}.`, file, at);
        continue;
      }
      seen.add(entry.id);
      if (name === "physical_approximation") {
        const piecesBad = own(entry, "pieces") ? piecesWrong(add, entry, at, file, example) : null;
        if (piecesBad) add("detail.field", `${file}: the entry ${show(entry.id)} ${piecesBad[0]}.`, file, `${at}.${piecesBad[1]}`);
        if (own(entry, "parameters")) parametersHeld(add, entry, at, file, known);
        flowsHeld(add, entry, at, file, known);
      }
      if (entry.applies_to === "run") continue;
      // A member of a population the view declares is taken by its form (memberIdsWrong holds its number).
      const stray = Object.entries(entry.applies_to).flatMap(([key, items]) => items.filter((item) => !declared[key].has(item) && !(key === "entities" && populationOf(item, populations))).map((item) => [key, item]))[0];
      if (stray) add("detail.applies", `${file}: the entry ${JSON.stringify(entry.id)} of ${name} applies to the ${words[stray[0]]} ${JSON.stringify(stray[1])}, which the view does not declare.`, file, `${at}.applies_to.${stray[0]}`);
    }
  }
  // A track whose id is past the limit is refused where it is declared (track.id) and is counted here neither: its id was
  // quoted by detail.physical (the table of sets of the D3 round).
  const physical = (Array.isArray(view.tracks) ? view.tracks : []).filter((track) => isObject(track) && isObject(track.origin) && NAMES.detail_physical_origins.includes(track.origin.kind) && !(typeof track.track_id === "string" && !withinIdLimit(track.track_id)));
  if (physical.length && detail.physical_approximation.length === 0) add("detail.physical", `${file}: the track ${JSON.stringify(physical[0].track_id)} is ${NAMES.detail_physical_origins.join(" or ")}, and the view declares no physical approximation.`, file, "detail.physical_approximation");
}

// ---------------------------------------------------------------- body models (body_model@1; revision 2.0, step 8)

/**
 * What is wrong with one body model's ports against its kind of the registry (BODY_MODELS.md, "What a validator would
 * hold"): [words, the field] or null. `bound` gains each frame a turning part binds; a frame is bound once. The tools'
 * validator holds the same (body_model_wrong).
 */
function bodyModelWrong(entry, kind, frames, tracks, entities, shapes, bound) {
  const spec = NAMES.body_kinds[kind], ports = entry.ports, body = entry.entity_id;
  if (!(isObject(ports) && Object.keys(ports).every((port) => NAMES.body_ports.includes(port)))) return [`gives the ports ${isObject(ports) ? JSON.stringify(Object.keys(ports).sort()) : JSON.stringify(ports)}: of ${NAMES.body_ports.join(", ")}, and no other`, "ports"];
  const left = spec.required.find((port) => !own(ports, port));
  if (left !== undefined) return [`leaves out the port '${left}', which the kind '${kind}' requires`, "ports"];
  for (const [port, keys] of Object.entries(NAMES.body_port_keys)) {
    if (own(ports, port) && !(isObject(ports[port]) && Object.keys(ports[port]).length === keys.length && keys.every((key) => own(ports[port], key)))) return [`gives the port ${port} that is not an object of ${keys.join(", ")}`, `ports.${port}`];
  }
  const entity = typeof body === "string" ? entities.get(body) : undefined;
  const frameOf = isObject(entity) ? ownValue(entity, "frame_id") : undefined;
  const pose = own(ports, "pose") ? ports.pose.frame_id : undefined;
  const frameAt = (id) => (typeof id === "string" ? frames.get(id)?.frame : undefined);
  if (own(ports, "pose")) {
    const frame = frameAt(pose), track = isObject(frame) && typeof frame.pose_track_id === "string" ? tracks.get(frame.pose_track_id)?.track : undefined;
    if (!(pose === frameOf && frameOf !== undefined && isObject(track) && track.kind === "rigid_pose")) return [`binds to its pose the frame ${show(pose)}, which is not the frame of ${show(body)} that a track of kind rigid_pose moves`, "ports.pose.frame_id"];
  }
  if (own(ports, "shape")) {
    const named = ports.shape.representation_id, stands = ports.shape.stands_for, shape = typeof named === "string" ? shapes.get(named) : undefined;
    if (!(isObject(shape) && shape.entity_id === body && shape.frame_id === (pose ?? frameOf) && spec.shapes.includes(shape.kind))) return [`binds to its shape ${show(named)}, which is not a shape of ${show(body)} in its frame of the form ${spec.shapes.join(" or ")}`, "ports.shape.representation_id"];
    if (!spec.surfaces.includes(stands)) return [`says its shape stands for ${show(stands)}: one of ${spec.surfaces.join(", ")}`, "ports.shape.stands_for"];
  }
  const parts = new Set();
  if (own(ports, "turning")) {
    const given = ports.turning;
    if (!(Array.isArray(given) && given.length)) return ["gives turning parts that are not a list of one or more", "ports.turning"];
    for (const [k, part] of given.entries()) {
      const where = `ports.turning[${k}]`;
      if (!(isObject(part) && NAMES.turning_required.every((key) => own(part, key)) && Object.keys(part).every((key) => NAMES.turning_keys.includes(key)))) return [`gives a turning part that is not an object of ${NAMES.turning_required.join(", ")} and state_track_id`, where];
      const frame = frameAt(part.frame_id);
      if (!(isObject(frame) && frame.parent_frame_id === (pose ?? frameOf) && isObject(frame.phase_attachment))) return [`binds the frame ${show(part.frame_id)}, which does not hang from the body's frame by a phase`, `${where}.frame_id`];
      if (bound.has(part.frame_id)) return [`binds the frame ${show(part.frame_id)} twice`, `${where}.frame_id`];
      bound.add(part.frame_id);
      const owner = typeof part.entity_id === "string" ? entities.get(part.entity_id) : undefined;
      if (!(isObject(owner) && ownValue(owner, "frame_id") === part.frame_id)) return [`binds the entity ${show(part.entity_id)} to the frame ${show(part.frame_id)}, which is not that entity's`, `${where}.entity_id`];
      parts.add(part.entity_id);
      for (const [key, allowed] of [["role", spec.roles], ["leaves", NAMES.leaves], ["foot", NAMES.feet]]) {
        if (!allowed.includes(part[key])) return [`gives a turning part the ${key} ${show(part[key])}: one of ${allowed.join(", ")}`, `${where}.${key}`];
      }
      const drawn = isObject(frame.origin) && frame.origin.kind === "illustrative";
      if (part.foot === "mount" && drawn) return [`stands the part ${show(part.entity_id)} on its mount, and the run declares its frame an illustration: its foot is placed`, `${where}.foot`];
      if (own(part, "state_track_id")) {
        const track = typeof part.state_track_id === "string" ? tracks.get(part.state_track_id)?.track : undefined, quantity = isObject(track) ? track.quantity : undefined;
        const records = isObject(track) && Array.isArray(track.entity_ids) && track.entity_ids.includes(part.entity_id);
        if (!(isObject(track) && track.kind === "quantity" && isObject(quantity) && own(quantity, "categories") && records)) return [`gives the state ${show(part.state_track_id)}, which is not a quantity with categories that records ${show(part.entity_id)}`, `${where}.state_track_id`];
      }
    }
  }
  if (own(ports, "places")) {
    const given = ports.places;
    if (!(Array.isArray(given) && given.length)) return ["gives places that are not a list of one or more", "ports.places"];
    for (const [k, item] of given.entries()) {
      const where = `ports.places[${k}]`;
      if (!(isObject(item) && Object.keys(item).length === NAMES.place_keys.length && NAMES.place_keys.every((key) => own(item, key)))) return [`gives a place that is not an object of ${NAMES.place_keys.join(", ")}`, where];
      const place = typeof item.place === "string" ? ownValue(spec.places, item.place) : undefined;
      if (place === undefined) return [`gives the place ${show(item.place)}: one of ${Object.keys(spec.places).join(", ")}`, `${where}.place`];
      if (!place.displays.includes(item.display)) return [`shows a quantity at ${show(item.place)} as ${show(item.display)}: it takes ${place.displays.join(", ")}`, `${where}.display`];
      const track = typeof item.track_id === "string" ? tracks.get(item.track_id)?.track : undefined, quantity = isObject(track) ? track.quantity : undefined;
      const whose = place.of === "body" ? new Set([body]) : parts;
      const records = isObject(track) && Array.isArray(track.entity_ids) && track.entity_ids.some((id) => whose.has(id));
      if (!(isObject(track) && track.kind === "quantity" && isObject(quantity) && records)) return [`shows ${show(item.track_id)}, which is not a quantity that records ${place.of === "body" ? "the body" : "a bound turning part"}`, `${where}.track_id`];
      const display = NAMES.body_displays[item.display], single = !own(quantity, "components") && !own(quantity, "members");
      if (!(display.roles.includes(quantity.role) && single)) return [`shows ${show(item.track_id)} as ${show(item.display)}, which takes a quantity of one number of the role ${display.roles.join(" or ")}`, `${where}.display`];
      if (display.signed && (!(isText(quantity.sign) || NAMES.directions.includes(quantity.directed)) || own(quantity, "categories"))) return [`shows ${show(item.track_id)} as ${show(item.display)}, which takes a quantity that is signed (its sign in words) or directed, and no category`, `${where}.display`];
    }
  }
  return null;
}

/**
 * A view's body models (revision 2.0, step 8; BODY_MODELS.md): an optional list; where it lists any, the run requires
 * body_model@1 (capability.undeclared). Each entry: its fields and no other, an id of its own; an entity the view declares
 * that no other entry names; a kind the registry names; its ports against the kind (bodyModelWrong); an origin
 * (origin.kind) of the kind illustrative; a taxon, where given, a whole number from 1 (taxonWrong). Each body.model. The
 * tools' validator holds the same (check_body_models).
 */
function checkBodyModels(add, view, entities, frames, tracks, file, required) {
  if (!own(view, "body_models")) return;
  const given = view.body_models;
  if (!Array.isArray(given)) return add("body.model", `${file}: body_models is not a list.`, file, "body_models");
  if (given.length && !required.has(NAMES.body_model_capability)) add("capability.undeclared", `${file}: the view lists ${given.length} body models, which need ${NAMES.body_model_capability}, and the run does not require it.`, file, "required_capabilities");
  const shapes = new Map((Array.isArray(view.representations) ? view.representations : []).filter((shape) => isObject(shape) && typeof shape.representation_id === "string").map((shape) => [shape.representation_id, shape]).reverse());
  const seen = new Set(), bodies = new Set(), bound = new Set();
  for (const [m, entry] of given.entries()) {
    const at = `body_models[${m}]`;
    if (!(isObject(entry) && NAMES.body_model_required.every((key) => own(entry, key)) && Object.keys(entry).every((key) => NAMES.body_model_keys.includes(key)))) {
      add("body.model", `${file}: the body model at ${at} is not an object of ${NAMES.body_model_required.join(", ")}, and taxon, and nothing more.`, file, at);
      continue;
    }
    const name = entry.body_model_id;
    if (!isId(name) || seen.has(name)) {
      add("body.model", `${file}: the body model at ${at} has no id of its own.`, file, `${at}.body_model_id`);
      continue;
    }
    seen.add(name);
    const what = `the body model ${show(name)}`, body = entry.entity_id;
    if (!(typeof body === "string" && isObject(entities.get(body)))) {
      add("body.model", `${file}: ${what} names the entity ${show(body)}, which the view does not declare.`, file, `${at}.entity_id`);
      continue;
    }
    if (bodies.has(body)) {
      add("body.model", `${file}: ${what} names the entity ${show(body)}, which another body model names: one model an entity.`, file, `${at}.entity_id`);
      continue;
    }
    bodies.add(body);
    if (!(typeof entry.kind === "string" && own(NAMES.body_kinds, entry.kind))) {
      add("body.model", `${file}: ${what} is of the kind ${show(entry.kind)}, which the registry does not name (${Object.keys(NAMES.body_kinds).join(", ")}).`, file, `${at}.kind`);
      continue;
    }
    origin(add, entry.origin, file, `${at}.origin`);
    if (isObject(entry.origin) && NAMES.origins.includes(entry.origin.kind) && entry.origin.kind !== NAMES.body_origin) add("body.model", `${file}: ${what} gives the origin ${show(entry.origin.kind)}: a model is always ${NAMES.body_origin}.`, file, `${at}.origin.kind`);
    const wrongTaxon = own(entry, "taxon") ? taxonWrong(entry.taxon) : null;
    if (wrongTaxon) add("body.model", `${file}: ${what} ${wrongTaxon}.`, file, `${at}.taxon`);
    const wrong = bodyModelWrong(entry, entry.kind, frames, tracks, entities, shapes, bound);
    if (wrong) add("body.model", `${file}: ${what} ${wrong[0]}.`, file, `${at}.${wrong[1]}`);
  }
}

// ---------------------------------------------------------------- domains (sections 8.2, 8.3 and 8.5)

/**
 * A static array a domain names (an epoch's own, or a curve entry's material coordinates), held to its form: declared,
 * named once, `dtype` over `axes` with `rows` rows (null: any), each axis of `mapped` mapped to a list of ids, a component
 * axis to its components and no other axis mapped, in one chunk (large static tiling is reserved, section 11.2), and no
 * time bounds on it (no time indexes it). Its id, or null
 * where it cannot be read on, said as `code` (a descriptor that cannot be read is said with the index, and an array named
 * twice as array.shared). Its values are held when they are read (package.js).
 */
function staticArray({ add, index, used, file }, key, where, { dtype, axes, rows = null, mapped = [], code = "track.array", what, tail = null }) {
  if (index.broken.has(key)) return null;
  const d = typeof key === "string" ? index.arrays[key] : null;
  if (!d) return add(code, `${file}: ${what} names the array ${JSON.stringify(key)}, which is not declared.`, file, where), null;
  if (used.has(key)) return add("array.shared", `${file}: the array ${JSON.stringify(key)} is named by ${used.get(key)} and by ${where}.`, file, where), null;
  used.set(key, where);
  const components = NAMES.component_axes;
  let fits = d.dtype === dtype && JSON.stringify(d.axes) === JSON.stringify(axes) && (rows === null || d.shape[0] === rows) && d.chunks.length === 1;
  // Where `tail` is given, that shape after its rows (a seam's two places of three numbers).
  fits = fits && (tail === null || JSON.stringify(d.shape.slice(1)) === JSON.stringify(tail));
  fits = fits && axes.every((axis) => (mapped.includes(axis) ? Array.isArray(ownValue(d.index_maps, axis)) : own(components, axis) ? JSON.stringify(ownValue(d.index_maps, axis)) === JSON.stringify(components[axis]) : !own(d.index_maps, axis)));
  if (!fits) {
    const named = axes.map((axis) => (mapped.includes(axis) ? `, its ${axis} axis mapped to the ids of its places` : own(components, axis) ? `, its ${axis} axis mapped to ${JSON.stringify(components[axis])}` : `, its ${axis} axis not mapped`)).join("");
    return add(code, `${file}: the array ${JSON.stringify(key)} is ${d.dtype} ${JSON.stringify(d.axes)} ${JSON.stringify(d.shape)} in ${d.chunks.length} chunks; ${what} is a static ${dtype} array over ${JSON.stringify(axes)}${rows === null ? "" : ` of ${rows} rows`}${tail === null ? "" : ` (${JSON.stringify(tail)} after its rows)`}${named}, in one chunk.`, file, where), null;
  }
  const bounded = d.chunks.findIndex((chunk) => own(chunk, "time_min_s") || own(chunk, "time_max_s"));
  if (bounded >= 0) return add("chunk.time", `${index.file}: chunk ${bounded} of the static array ${JSON.stringify(key)} gives time bounds; no time indexes it.`, index.file, `arrays.${key}.chunks[${bounded}]`), null;
  return key;
}

/** Whether a stream segment's support lies inside an epoch [start_s, end_s): one that excludes its end (it ends in a
 *  left-limit sample, the state just before that time) may end where the epoch ends; a null end is the run's end. */
const insideEpoch = (support, epoch) => epoch.start_s <= support.start_s && (epoch.end_s === null || support.end_s < epoch.end_s || (!support.end_inclusive && support.end_s === epoch.end_s));

/**
 * Whether a list of epochs is as the contract holds a domain's topology epochs (section 8.5), and a field's (FIELDS.md,
 * held as a domain's): at least one, in time order inside the run with no gap and no overlap, each starting where the one
 * before ends as the same number, each with an id of its own, a start_s and an end_s after it or null (the run's end, the
 * last's only), and each giving what `more` asks of it. `time` is the run's { start_s, end_s }, null where it cannot be
 * read. The tools' validator holds the same (epochs_in_order).
 */
function epochsInOrder(epochs, time, more = () => true) {
  if (!(Array.isArray(epochs) && epochs.length > 0)) return false;
  const names = new Set();
  for (const [k, epoch] of epochs.entries()) {
    let good = isObject(epoch) && isId(epoch.epoch_id) && !names.has(epoch.epoch_id) && isNumber(epoch.start_s) && own(epoch, "end_s");
    good = good && (epoch.end_s === null || (isNumber(epoch.end_s) && epoch.start_s < epoch.end_s));
    good = good && more(epoch);
    // In order with no gap and no overlap: each starts where the one before ends, as the same number.
    good = good && (k === 0 || sameTime(epoch.start_s, epochs[k - 1].end_s)) && (epoch.end_s !== null || k === epochs.length - 1);
    good = good && (!time || (time.start_s <= epoch.start_s && (epoch.end_s === null || epoch.end_s <= time.end_s)));
    if (!good) return false;
    names.add(epoch.epoch_id);
  }
  return true;
}

/**
 * One domain of a view, of a kind this reader reads (section 8.3): where the elements a track's values lie on are, and its
 * topology epochs (section 8.5), over which the number and the meaning of its elements stay fixed: each [start_s, end_s),
 * in time order, starting where the one before ends as the same number, inside the run, a null end the run's end and the
 * last's only. The tools' validator holds the same classes (Domain, CurveDomain, ...), method for method.
 *
 * This class holds what every kind shares: the declaration and its epochs (sound), an epoch's static arrays
 * (checkStatics), and a track's entry against the epoch it names (checkEntry, sameIds). A kind adds what differs: its
 * element axes (ELEMENTS) and an epoch's static arrays (STATICS), what else an epoch gives (epochFields), its own rules of
 * an epoch (checkEpoch), where an entry's ids come from (entryIds, ready), and its rules over the tracks on it
 * (checkTracks). DOMAINS names the class of each kind. `scope` is { add, index, file, used } of the run's check.
 */
export class Domain {
  static KIND = null; // its `kind` in a view
  static CAPABILITY = null; // what a run with a domain of the kind requires of its reader, beside its tracks' own
  // Each element axis: the epoch's field that counts its elements, their least number, the epoch's field that lists their
  // ids (null: the arrays over them list their ids, as a curve's do), and their words.
  static ELEMENTS = {};
  // An epoch's static arrays, by their role in its `arrays`: dtype, axes, the number of rows (a function of the epoch, or
  // null), whether the epoch must give it, the code of one that is not so, its words, and its own check of its values.
  static STATICS = {};
  static IDS_CODE = null; // the code of an array whose ids are not its elements', where the arrays list the ids
  static FLAGS = []; // the fields of a declaration of the kind that are true or false where it gives them
  static PLACED = "a declared entity and frame"; // what a declaration of the kind names, in the words of domain.field

  constructor(data, at, scope) {
    this.data = data;
    this.at = at;
    this.id = data.domain_id;
    this.entity = data.entity_id;
    this.frame = data.frame_id;
    this.epochs = new Map(data.epochs.map((epoch) => [epoch.epoch_id, epoch]));
    this.scope = scope;
    /** Each epoch's static arrays whose form is sound, by role: what the reader reads (package.js). */
    this.statics = new Map();
  }

  /**
   * Whether a declaration of the kind is sound: its entity and frame declared, and its epochs in time order inside the
   * run with no gap and no overlap, each with an id of its own, its start and end, its counts and what else the kind
   * asks. `time` is the run's { start_s, end_s }, null where it cannot be read.
   */
  static sound(data, entities, frames, time) {
    const good = entities.has(data.entity_id) && (data.frame_id === "world" || frames.has(data.frame_id)) && this.FLAGS.every((key) => !own(data, key) || typeof data[key] === "boolean");
    return good && epochsInOrder(data.epochs, time, (epoch) => Object.values(this.ELEMENTS).every((spec) => isWhole(ownValue(epoch, spec.count)) && epoch[spec.count] >= spec.least) && this.epochFields(epoch));
  }

  /** Whether an epoch gives what the kind asks beyond its id, its times and its counts. */
  static epochFields() {
    return true;
  }

  /** What an epoch of the kind gives, in words. */
  static wants() {
    return Object.values(this.ELEMENTS).map((spec) => `a ${spec.count} of at least ${spec.least}`).join(" and ");
  }

  /** The epochs of a sound declaration: each one's static arrays, and the kind's own rules of it. */
  checkEpochs(entities, lives, end) {
    for (const [k, epoch] of this.data.epochs.entries()) {
      const arrays = this.checkStatics(epoch, k);
      this.statics.set(epoch.epoch_id, arrays);
      this.checkEpoch(epoch, k, arrays, entities, lives, end);
    }
  }

  /** An epoch's static arrays (STATICS), each held to its form and named once. Returns { role: its id, or null where it
   *  cannot be read (said; or its chunks cannot be located, which is said with the index) } for each it gives. */
  checkStatics(epoch, k) {
    const named = isObject(epoch.arrays) ? epoch.arrays : {}, out = {};
    for (const [role, spec] of Object.entries(this.constructor.STATICS)) {
      if (!own(named, role)) continue;
      const id = staticArray(this.scope, named[role], `${this.at}.epochs[${k}].arrays.${role}`, { dtype: spec.dtype, axes: spec.axes, rows: spec.rows ? spec.rows(epoch) : null, code: spec.code, what: `the ${spec.words} of the epoch ${JSON.stringify(epoch.epoch_id)} of the domain ${JSON.stringify(this.id)}`, tail: spec.tail ?? null });
      out[role] = id !== null && this.scope.index.sound.has(id) ? id : null;
    }
    return out;
  }

  /** The kind's own rules of one epoch, its static arrays held (`arrays`, as checkStatics gives them). */
  checkEpoch() {}

  /** Whether a track's entries can be held against the epochs (a kind may need more of the track first: said by the track's own check). */
  ready() {
    return true;
  }

  /** The ids of the elements of a track's entry in an epoch, by axis (null: known by their places), and the static arrays of
   *  the entry the reader reads: { ids, statics }; null where they cannot be had (said). */
  entryIds(track, item, epoch) {
    return { ids: Object.fromEntries(Object.entries(this.constructor.ELEMENTS).map(([axis, spec]) => [axis, ownValue(epoch, spec.ids) ?? null])), statics: {} };
  }

  /**
   * A track's entry against the epoch it names: one of the domain's, holding the entry's segment (`support`, undefined
   * where it cannot be read), and the number (and, where the arrays list them, the ids) of each element axis of each of
   * its arrays the epoch's. Returns { epoch, ids, statics } where the entry is sound; null, with the problem said.
   */
  checkEntry(track, item, support) {
    const { add, index, file } = this.scope, Kind = this.constructor, field = "topology_epoch", named = ownValue(item.entry, field);
    const epoch = typeof named === "string" ? this.epochs.get(named) : undefined;
    if (!epoch) return add("track.epoch", `${file}: the ${track.kind} track ${JSON.stringify(item.track)} names the epoch ${JSON.stringify(named)} for ${JSON.stringify(item.segment)}, which its domain ${JSON.stringify(this.id)} does not have (${JSON.stringify([...this.epochs.keys()])}).`, file, `${item.at}.${field}`), null;
    if (support && !insideEpoch(support, epoch)) return add("track.epoch", `${file}: the segment ${JSON.stringify(item.segment)} of the ${track.kind} track ${JSON.stringify(item.track)} runs from ${support.start_s} to ${support.end_s}${support.end_inclusive ? "" : " (its end excluded)"}, outside its epoch ${JSON.stringify(epoch.epoch_id)}, [${epoch.start_s}, ${epoch.end_s}).`, file, `${item.at}.${field}`), null;
    const found = this.entryIds(track, item, epoch);
    if (!found) return null;
    for (const [axis, spec] of Object.entries(Kind.ELEMENTS)) {
      const count = epoch[spec.count], arrays = Object.entries(item.arrays).filter(([, id]) => index.arrays[id].axes.includes(axis));
      if (spec.ids === null) {
        if (found.ids[axis].length !== count) return add("track.epoch", `${file}: the ${track.kind} track ${JSON.stringify(item.track)} holds ${found.ids[axis].length} of ${spec.words} in ${JSON.stringify(item.segment)}, and its epoch ${JSON.stringify(epoch.epoch_id)} has ${count}.`, file, `${item.at}.arrays`), null;
        if (!this.sameIds(track, item, { [axis]: found.ids[axis] }, "its own")) return null;
        continue;
      }
      const wrong = arrays.find(([, id]) => index.arrays[id].shape[index.arrays[id].axes.indexOf(axis)] !== count);
      if (wrong) return add("track.epoch", `${file}: the array ${JSON.stringify(wrong[1])} of the ${track.kind} track ${JSON.stringify(item.track)} holds ${JSON.stringify(index.arrays[wrong[1]].shape)} in ${JSON.stringify(item.segment)}, and its epoch ${JSON.stringify(epoch.epoch_id)} has ${count} of ${spec.words}.`, file, `${item.at}.arrays.${wrong[0]}`), null;
    }
    return { epoch: epoch.epoch_id, ids: found.ids, statics: found.statics };
  }

  /** Whether each array of an entry lists, along each axis whose ids the arrays list, the ids `ids` gives, in the same order
   *  (said as the kind's IDS_CODE where one does not). */
  sameIds(track, item, ids, whose) {
    const { add, index, file } = this.scope, Kind = this.constructor;
    for (const [axis, reference] of Object.entries(ids)) {
      if (Kind.ELEMENTS[axis].ids !== null) continue;
      const wrong = Object.entries(item.arrays).find(([, id]) => index.arrays[id].axes.includes(axis) && JSON.stringify(ownValue(index.arrays[id].index_maps, axis)) !== JSON.stringify(reference));
      if (wrong) return add(Kind.IDS_CODE, `${file}: the array ${JSON.stringify(wrong[1])} of the ${track.kind} track ${JSON.stringify(item.track)} lists its ${axis}s as ${JSON.stringify(ownValue(index.arrays[wrong[1]].index_maps, axis))}, and ${whose} ${Kind.ELEMENTS[axis].words} are ${JSON.stringify(reference)} in ${JSON.stringify(item.segment)}: the same ids in the same order.`, file, `${item.at}.arrays.${wrong[0]}`), false;
    }
    return true;
  }

  /** The kind's own rules over the tracks that lie on it, once every entry is held. */
  checkTracks() {}
}

/**
 * A material curve (section 8.2): in each epoch a number of points, whose ids its curve track's arrays list, read from its
 * material coordinates (a static array of the curve's entry, strictly increasing, held when it is read: package.js; none
 * where the coordinate is the point's index). A material frame and a quantity on its points share them in each segment.
 */
export class CurveDomain extends Domain {
  static KIND = "material_curve";
  static ELEMENTS = { point: { count: "point_count", least: 2, ids: null, words: "a curve's points" } };
  static IDS_CODE = "curve.material";

  ready(track) {
    return isObject(track.material) && NAMES.material_coordinates.includes(track.material.coordinate);
  }

  entryIds(track, item) {
    const { add, index, file } = this.scope, coordinate = track.material.coordinate, named = isObject(item.entry.arrays) ? item.entry.arrays : {}, key = ownValue(named, "material") ?? null, where = `${item.at}.arrays.material`;
    if (coordinate === "index") {
      if (key !== null) return add("curve.material", `${file}: the curve track ${JSON.stringify(item.track)} counts its points by their index, and names material coordinates ${JSON.stringify(key)} in ${JSON.stringify(item.segment)}: an index has no array.`, file, where), null;
      return { ids: { point: ownValue(index.arrays[item.arrays.points].index_maps, "point") }, statics: {} };
    }
    if (key === null) return add("curve.material", `${file}: the curve track ${JSON.stringify(item.track)} gives no material coordinates (arrays.material) in ${JSON.stringify(item.segment)}, which its coordinate ${JSON.stringify(coordinate)} needs.`, file, where), null;
    if (!staticArray(this.scope, key, where, { dtype: "float64", axes: ["point"], mapped: ["point"], what: `the material coordinates of the curve track ${JSON.stringify(item.track)} in ${JSON.stringify(item.segment)}` })) return null;
    // Values whose chunks cannot be located are not read (said with the index), as the tools' validator does not.
    return { ids: { point: index.arrays[key].index_maps.point }, statics: index.sound.has(key) ? { material: key } : {} };
  }
}

/**
 * What is wrong with what joins what in an epoch of a surface, in words, or null, held in this order: the face_offsets
 * start at 0, go up by at least three for each face (a face has at least three vertices) and end at the length of
 * face_vertices; the epoch has no more vertices than face_vertices has places (a comparison, before anything is made);
 * each face's vertices are places of the epoch's vertices, none twice in one face; and every vertex is on a face. The
 * faces are counted by the offsets read, never by a number the package declares, so the one stamp for each vertex is
 * never longer than the data read. One pass over the typed arrays; the tools' validator holds the same (faces_wrong).
 * Which way round a face's vertices go is not held.
 */
export function facesWrong(offsets, vertices, vertexCount) {
  const faces = offsets.length - 1; // the epoch's face_count, which the offsets' form was held to
  if (offsets[0] !== 0) return `its face_offsets start at ${offsets[0]}, not 0`;
  for (let face = 0; face < faces; face += 1) if (!(offsets[face + 1] - offsets[face] >= 3)) return `its face ${face} runs from ${offsets[face]} to ${offsets[face + 1]} in face_vertices: a face has at least three vertices`;
  if (offsets[faces] !== vertices.length) return `its face_offsets end at ${offsets[faces]}, and it has ${vertices.length} face_vertices`;
  if (vertexCount > vertices.length) return `it has ${vertexCount} vertices and ${vertices.length} places in face_vertices: some vertex is on no face`;
  const stamp = new Uint32Array(vertexCount); // the last face (from 1) that named each vertex
  for (let face = 0; face < faces; face += 1) {
    for (let n = offsets[face]; n < offsets[face + 1]; n += 1) {
      const vertex = vertices[n];
      if (vertex >= vertexCount) return `its face ${face} names the vertex ${vertex}, and the epoch has ${vertexCount}`;
      if (stamp[vertex] === face + 1) return `its face ${face} names the vertex ${vertex} twice`;
      stamp[vertex] = face + 1;
    }
  }
  const alone = stamp.indexOf(0);
  return alone >= 0 ? `its vertex ${alone} is on no face` : null;
}

/** Whether a value is a list of ids for `count` elements: words, each once. */
const idsOf = (value, count) => Array.isArray(value) && value.length === count && value.every(isText) && new Set(value).size === value.length;

/**
 * A surface of polygons (sheet_geometry@1): in each epoch a number of vertices and of faces; what joins what, each face's
 * vertices by their places among the epoch's (face_offsets and face_vertices, static uint32 arrays, whose values are held
 * when they are read: package.js); the ids of its vertices and of its faces where it lists them (else each is known by
 * its place); the one entity each face is, where its faces are entities, as the cells of a sheet are (face_entity_ids),
 * each alive throughout the epoch; and its vertices, given one way only: a static array of the epoch where the surface
 * does not move, or the entries of one track of kind surface that name the epoch where it moves. Which way round a
 * face's vertices go is not held: a reader draws both sides. A surface may say it is flat (`flat`, true or false): where
 * it is true, every vertex of every epoch, static or sampled and not masked, has one height (one z, the same 64-bit
 * number) in the surface's frame, held when the vertices are read (package.js, SurfaceReader).
 */
export class SurfaceDomain extends Domain {
  static KIND = "surface";
  static CAPABILITY = NAMES.domain_capability.surface;
  static FLAGS = ["flat"];
  static ELEMENTS = {
    vertex: { count: "vertex_count", least: 3, ids: "vertex_ids", words: "a surface's vertices" },
    face: { count: "face_count", least: 1, ids: "face_ids", words: "a surface's faces" },
  };
  static STATICS = {
    face_offsets: { dtype: "uint32", axes: ["face_bound"], rows: (epoch) => epoch.face_count + 1, required: true, code: "surface.faces", words: "face offsets" },
    face_vertices: { dtype: "uint32", axes: ["face_vertex"], rows: null, required: true, code: "surface.faces", words: "face vertices" },
    vertices: { dtype: "float64", axes: ["vertex", "xyz"], rows: (epoch) => epoch.vertex_count, required: false, code: "surface.vertices", words: "vertices" },
  };
  static MOVING = "surface"; // the kind of track that gives its vertices where it moves

  /** An epoch of a surface names its arrays (`arrays`, an object with the two of what joins what), and lists the ids of its
   *  vertices and of its faces, where it lists them, as words, each once, one for each. */
  static epochFields(epoch) {
    const arrays = epoch.arrays;
    const good = isObject(arrays) && Object.entries(this.STATICS).every(([role, spec]) => !spec.required || own(arrays, role));
    return good && Object.values(this.ELEMENTS).every((spec) => !own(epoch, spec.ids) || idsOf(epoch[spec.ids], epoch[spec.count]));
  }

  static wants() {
    return `${super.wants()}, with its arrays (face_offsets and face_vertices) and, where it lists them, the ids of its vertices and of its faces, one for each, each once; and flat, where the domain says it, true or false`;
  }

  constructor(data, at, scope) {
    super(data, at, scope);
    /** Each epoch's face_population of a sound form, by the epoch's place (a large sheet's, revision 2.0, step 5). */
    this.facePopulations = new Map();
    /** Each epoch whose face_population is held against its population's declaration (checkFaces), by its place: { name,
     *  epochId }. Its members are held alive throughout it, and its face ids, when the population's tables are read. */
    this.faceEpochs = new Map();
  }

  /** The entity of each face. What joins what is held when its arrays are read. */
  checkEpoch(epoch, k, arrays, entities, lives, end) {
    if (own(epoch, "face_entity_ids")) this.checkEntities(epoch, `${this.at}.epochs[${k}]`, entities, lives, end);
    if (own(epoch, "face_population")) this.checkFacePopulation(epoch, k, `${this.at}.epochs[${k}]`);
  }

  /** A large sheet's epoch (revision 2.0, step 5) names the population its faces are the members of, face f its row f
   *  (face_population): here its form, and that the epoch gives its faces' entities one way at most; against the
   *  population, once every domain is read (checkFaces). Each is surface.entities. The tools' validator holds the same. */
  checkFacePopulation(epoch, k, at) {
    const { add, file } = this.scope, named = epoch.face_population, what = `the epoch ${JSON.stringify(epoch.epoch_id)} of the surface ${JSON.stringify(this.id)}`;
    if (own(epoch, "face_entity_ids")) return add("surface.entities", `${file}: ${what} gives both face_entity_ids and face_population: its faces' entities one way.`, file, `${at}.face_population`);
    const keys = NAMES.face_population_keys;
    if (!(isObject(named) && Object.keys(named).length === keys.length && keys.every((key) => own(named, key) && isId(named[key])))) return add("surface.entities", `${file}: ${what} gives face_population, which is an object of the id of a population (domain_id) and of one of its epochs (epoch_id), and nothing more.`, file, `${at}.face_population`);
    this.facePopulations.set(k, named);
  }

  /**
   * A large sheet's faces against the population each epoch names (face_population), once every domain of the view is read,
   * in whatever order the view lists them: a population of the view (one that is declared and not sound is said of
   * itself), one of its epochs, of as many members as the epoch has faces, whose time holds the epoch's (the lead's answer
   * 10). Each is surface.entities. What needs the population's tables (each member alive throughout the epoch, and the face
   * ids across the epochs) is held when they are read (package.js, SurfaceReader.verify). The tools' validator holds the
   * same (check_faces).
   */
  checkFaces(domains, declared, end) {
    const { add, file } = this.scope;
    for (const [k, named] of [...this.facePopulations].sort(([a], [b]) => a - b)) {
      const epoch = this.data.epochs[k], at = `${this.at}.epochs[${k}].face_population`, what = `the epoch ${JSON.stringify(epoch.epoch_id)} of the surface ${JSON.stringify(this.id)}`;
      const population = domains.get(named.domain_id), name = named.domain_id;
      if (!(population instanceof PopulationDomain)) {
        if (!declared.has(name)) add("surface.entities", `${file}: ${what} names for its faces the population ${JSON.stringify(name)}, which the view does not declare.`, file, at);
        continue;
      }
      const theirs = population.epochs.get(named.epoch_id);
      if (!theirs) {
        add("surface.entities", `${file}: ${what} names the epoch ${JSON.stringify(named.epoch_id)} of the population ${JSON.stringify(name)}, which it does not have (${JSON.stringify([...population.epochs.keys()].sort())}).`, file, at);
        continue;
      }
      if (theirs.member_count !== epoch.face_count) {
        add("surface.entities", `${file}: ${what} has ${epoch.face_count} faces, and the epoch ${JSON.stringify(theirs.epoch_id)} of the population ${JSON.stringify(name)} ${theirs.member_count} members: a face for each.`, file, at);
        continue;
      }
      const start = epoch.start_s, stop = epoch.end_s;
      if (!(theirs.start_s <= start && (theirs.end_s === null || (stop !== null && stop <= theirs.end_s)))) {
        add("surface.entities", `${file}: ${what} runs from ${start} to ${stop}, outside the epoch ${JSON.stringify(theirs.epoch_id)} of the population ${JSON.stringify(name)}, [${theirs.start_s}, ${theirs.end_s}): its time lies inside it.`, file, at);
        continue;
      }
      this.faceEpochs.set(k, { name, epochId: theirs.epoch_id });
    }
    // With no epoch that names a population, the face ids are held here; else when the tables are read.
    if (!this.facePopulations.size) this.checkFaceIds(new Map());
  }

  /** Each epoch gives its vertices one way: its static array, or the entries of one track of kind surface that name it.
   *  Decided by the declarations alone (an array or a track that cannot be read is said by its own check). */
  checkTracks(tracks) {
    const { add, file } = this.scope, Kind = this.constructor;
    for (const [k, epoch] of this.data.epochs.entries()) {
      const moving = [...tracks].filter(([, { track }]) => track.kind === Kind.MOVING && track.domain_id === this.id && Array.isArray(track.segments) && track.segments.some((entry) => isObject(entry) && entry.topology_epoch === epoch.epoch_id)).map(([name]) => name).sort();
      const fixed = own(epoch.arrays, "vertices");
      if (Number(fixed) + moving.length === 1) continue;
      const ways = [...(fixed ? ["a static array"] : []), ...moving.map((name) => `the track ${JSON.stringify(name)}`)];
      add("surface.vertices", `${file}: the epoch ${JSON.stringify(epoch.epoch_id)} of the surface ${JSON.stringify(this.id)} gives its vertices ${ways.length ? ways.join(" and ") : "no way"}: exactly one way, a static array (arrays.vertices) or one track of kind ${Kind.MOVING} whose entries name it.`, file, `${this.at}.epochs[${k}].arrays`);
    }
  }

  /** The entity of each face (a sheet whose faces are entities): one declared entity for each face, each once, each alive
   *  throughout the epoch, [start_s, end_s) (the last's: to the run's end), compared exactly as numbers. */
  checkEntities(epoch, at, entities, lives, end) {
    // A member of a population is no declared entity here: a large sheet names its population (face_population).
    const { add, file } = this.scope, named = epoch.face_entity_ids, known = (id) => (entities instanceof Known ? entities.declared(id) : entities.has(id));
    if (!(Array.isArray(named) && named.length === epoch.face_count && named.every((id) => typeof id === "string" && known(id)) && new Set(named).size === named.length)) return add("surface.entities", `${file}: the epoch ${JSON.stringify(epoch.epoch_id)} of the surface ${JSON.stringify(this.id)} names in face_entity_ids one declared entity for each of its ${epoch.face_count} faces, each once.`, file, `${at}.face_entity_ids`);
    const start = epoch.start_s, limit = epoch.end_s ?? end;
    for (const id of named) {
      const life = lives.get(id);
      if (!life) continue; // its lifetime cannot be read, which is said of the entity
      if (!((life.birth_s === null || life.birth_s <= start) && (life.death_s === null || limit === null || life.death_s >= limit))) return add("surface.entities", `${file}: the face of ${JSON.stringify(id)} in the epoch ${JSON.stringify(epoch.epoch_id)} of the surface ${JSON.stringify(this.id)} is not alive throughout the epoch, [${start}, ${limit}): its lifetime is [${life.birth_s}, ${life.death_s}).`, file, `${at}.face_entity_ids`);
    }
  }

  /** A face's id keeps its meaning from one epoch to the next: where two epochs both list face ids and face entities, an id
   *  that stands in both names the same entity in both (said once for each later epoch, as surface.entities). A face's
   *  entity is its face_entity_ids', or its member's, where its epoch names a population that is held and the face is its
   *  member's (`members`: a function of a face's place to its member's id, by the epoch's place). Nothing is held where an
   *  epoch lists either not, nor of vertex ids. The tools' validator holds the same (check_face_ids). */
  checkFaceIds(members, add = this.scope.add) {
    const file = this.scope.file, seen = new Map(); // a face id -> { entity, epoch }: the entity it names, the epoch that first gave it
    for (const [k, epoch] of this.data.epochs.entries()) {
      const ids = ownValue(epoch, "face_ids");
      const named = members.has(k) && Array.isArray(ids) ? ids.map((_, place) => members.get(k)(place)) : ownValue(epoch, "face_entity_ids");
      if (!(Array.isArray(ids) && Array.isArray(named) && named.length === ids.length && named.every((item) => typeof item === "string"))) continue;
      const wrong = ids.findIndex((face, n) => seen.has(face) && seen.get(face).entity !== named[n]);
      if (wrong >= 0) add("surface.entities", `${file}: the face id ${JSON.stringify(ids[wrong])} names ${JSON.stringify(named[wrong])} in the epoch ${JSON.stringify(epoch.epoch_id)} of the surface ${JSON.stringify(this.id)}, and ${JSON.stringify(seen.get(ids[wrong]).entity)} in its earlier epoch ${JSON.stringify(seen.get(ids[wrong]).epoch)}: a face's id keeps its meaning, and what is new has an id of its own.`, file, `${this.at}.epochs[${k}].face_ids`);
      for (const [n, face] of ids.entries()) if (!seen.has(face)) seen.set(face, { entity: named[n], epoch: epoch.epoch_id });
    }
  }
}

// ---------------------------------------------------------------- populations (revision 2.0, step 5)

/** The ids of a view's domains of the kind population, by their declaration, sound or not: an id of a member's form for
 *  one of them is a member's (POPULATIONS.md, "A member's id"). The tools' validator holds the same (declared_populations). */
export function declaredPopulations(view) {
  return new Set(listOf(view, "domains").filter((item) => isObject(item) && item.kind === "population" && isId(item.domain_id)).map((item) => item.domain_id));
}

/** The population of which `text` names a member by its form (the id before its first mark), where that is one of
 *  `populations`; else null. Whether its number is written the one way and stands in a table is held apart. */
export function populationOf(text, populations) {
  const parts = memberParts(text);
  return parts && populations.has(parts[0]) ? parts[0] : null;
}

/**
 * The view's declared entities, by id; and, where an entity's id is taken, every id of a member's form for a population
 * the view declares (answer 7): `has` takes such an id by its form, and whether its number is written the one way and
 * stands in its population's tables is held once, as entity.id (memberIdsWrong). `declared` tells a declared entity from a
 * member. The tools' validator holds the same (Known).
 */
export class Known extends Map {
  constructor(entries = [], populations = new Set()) {
    super(entries);
    this.populations = populations;
  }

  has(key) {
    return typeof key === "string" && (super.has(key) || populationOf(key, this.populations) !== null);
  }

  declared(key) {
    return typeof key === "string" && super.has(key);
  }
}

/**
 * Each sound entity's lifetime { birth_s, death_s }, by id; and a member's, read from its population's tables where the
 * population is held, which the whole check finds (package.js, PopulationReader.verify) and gives here (`populations`: the
 * held ones' readers, by id). A member of a population that is not held has none that can be read. The tools' validator
 * holds the same (Lives).
 */
export class Lives extends Map {
  constructor(entries = []) {
    super(entries);
    this.populations = new Map();
  }

  get(key) {
    if (typeof key === "string" && super.has(key)) return super.get(key);
    const parts = memberParts(key), population = parts ? this.populations.get(parts[0]) : undefined, number = population ? memberNumber(parts[1]) : null;
    return number === null ? undefined : (population.life(number) ?? undefined);
  }

  has(key) {
    return this.get(key) !== undefined;
  }
}

/** The row of `number` in a table's numbers (strictly increasing, typed), by bisection; -1 where it is not there. */
export function standsIn(numbers, number) {
  let low = 0, high = numbers.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (numbers[middle] < number) low = middle + 1;
    else high = middle;
  }
  return low < numbers.length && numbers[low] === number ? low : -1;
}

/**
 * What is wrong with the values of one epoch's table of a population (POPULATIONS.md, answer 8), in words, or null, held
 * in this order: its numbers increase strictly; each flag is 0 or 1; a member both born and retired within the run is born
 * strictly before its death; a member's parent is not its own number; and every member is alive at some time in the
 * epoch, [start_s, end_s) (a null end_s: the run's end, `end`, which is in it; null where it cannot be read). `columns`: by
 * role, each the epoch's rows as read (typed), `numbers` among them and each other column with the one it pairs with. A
 * birth or a death that is not finite is said as value.finite, where its array is read. One pass for each rule; nothing is
 * made the size of the table. The tools' validator holds the same (table_wrong).
 */
export function tableWrong(columns, epoch, end) {
  const numbers = columns.numbers, n = numbers.length;
  for (let k = 1; k < n; k += 1) if (!(numbers[k] > numbers[k - 1])) return `its numbers do not increase strictly: ${numbers[k - 1]} at row ${k - 1} and ${numbers[k]} at row ${k}`;
  for (const [, flag] of [...NAMES.population_pairs, NAMES.seam_pair]) {
    const values = columns[flag];
    if (!values) continue;
    for (let k = 0; k < values.length; k += 1) if (values[k] > 1) return `its ${flag} at row ${k} is ${values[k]}: a flag is 0 or 1`;
  }
  const { born, birth_s: birth, retired, death_s: death, has_parent: has, parent } = columns;
  if (born && retired) for (let k = 0; k < n; k += 1) if (born[k] && retired[k] && !(birth[k] < death[k])) return `the member ${numbers[k]} is born at ${birth[k]} and retired at ${death[k]}: a birth is strictly before its death`;
  if (has) for (let k = 0; k < n; k += 1) if (has[k] && parent[k] === numbers[k]) return `the member ${numbers[k]} is its own parent`;
  // A junction's two ends in one population are two members (answer 10); a seam's two places are not one place, compared
  // as numbers (+0 and -0 are one), as a segment's two ends are.
  const { from: first, to: second, has_seam: seamed, seam } = columns, size = 3 * NAMES.seam_ends;
  if (first && second) for (let k = 0; k < n; k += 1) if (first[k] === second[k]) return `the junction ${numbers[k]} has both its ends at the member ${first[k]}: a junction joins two different members`;
  if (seamed) for (let k = 0; k < n; k += 1) if (seamed[k] && [0, 1, 2].every((c) => seam[size * k + c] === seam[size * k + 3 + c])) return `the seam of the junction ${numbers[k]} has its two places at one place`;
  for (let k = 0; k < n; k += 1) if (!aliveIn(epoch, end, columns, k)) return `the member ${numbers[k]} is alive at no time of the epoch`;
  return null;
}

/** A junction's two ends, as row k of a table gives them by its columns: each null where its column is not given (a
 *  constant end, or no junction). The tools' validator holds the same (ends_of). */
export function endsOf(columns, k) {
  return Object.keys(NAMES.junction_ends).map((end) => (columns[end] ? columns[end][k] : null));
}

/** Whether the member of row k of a table (`columns`) is alive at some time in an epoch, [start_s, end_s) (a null end_s: to
 *  the run's end, `end`, which is in it; null where it cannot be read). The tools' validator holds the same (alive_in). */
export function aliveIn(epoch, end, columns, k) {
  const { born, birth_s: birth, retired, death_s: death } = columns, stop = epoch.end_s;
  const low = born && born[k] ? Math.max(epoch.start_s, birth[k]) : epoch.start_s;
  return (!retired || !retired[k] || low < death[k]) && (stop !== null ? low < stop : end === null || low <= end);
}

/** A member's birth, death and parent, as row k of a table gives them: each null where its flag is 0 or its pair is not
 *  given (born at the run's start, there at its end, no parent). The tools' validator holds the same (life_of). */
export function lifeOf(columns, k) {
  return NAMES.population_pairs.map(([value, flag]) => (columns[flag] && columns[flag][k] === 1 ? columns[value][k] : null));
}

/**
 * What is wrong across the epochs' tables of a population, in words, or null, held in this order: a member that stands in
 * two epochs has the same birth, death and parent in both (the same flag, and where it is 1 the same number); a member is
 * listed in the table of every epoch it is alive at some time in (who is in an epoch's table: every member alive at some
 * time in it), so that a member's life read from the epoch in force at a time is its life; and every parent is a number of
 * the population, of some epoch's table. `tables`: [[epoch, columns]] in the epochs' order, each one tableWrong holds
 * sound. A member is found in another epoch by bisection. `end`: the run's end, as tableWrong takes it. The tools'
 * validator holds the same (tables_wrong).
 */
export function tablesWrong(tables, end) {
  for (const [e, [epoch, columns]] of tables.entries()) {
    const numbers = columns.numbers;
    for (let k = 0; k < numbers.length; k += 1) {
      for (const [earlier, other] of tables.slice(0, e)) {
        const found = standsIn(other.numbers, numbers[k]);
        if (found < 0) continue;
        const a = [...lifeOf(other, found), ...endsOf(other, found)], b = [...lifeOf(columns, k), ...endsOf(columns, k)];
        if (a.some((value, m) => value !== b[m])) return `the member ${numbers[k]} stands in the epochs ${JSON.stringify(earlier.epoch_id)} and ${JSON.stringify(epoch.epoch_id)} with another birth, death, parent or end in one`;
        break;
      }
    }
  }
  for (const [epoch, columns] of tables) {
    for (let k = 0; k < columns.numbers.length; k += 1) {
      for (const [later, other] of tables) if (later !== epoch && aliveIn(later, end, columns, k) && standsIn(other.numbers, columns.numbers[k]) < 0) return `the member ${columns.numbers[k]} of the epoch ${JSON.stringify(epoch.epoch_id)} is alive at some time in the epoch ${JSON.stringify(later.epoch_id)}, whose table does not list it`;
    }
  }
  for (const [epoch, columns] of tables) {
    const { has_parent: has, parent } = columns;
    for (let k = 0; has && k < has.length; k += 1) if (has[k] && !tables.some(([, other]) => standsIn(other.numbers, parent[k]) >= 0)) return `the member ${columns.numbers[k]} of the epoch ${JSON.stringify(epoch.epoch_id)} has the parent ${parent[k]}, which is no number of the population`;
  }
  return null;
}

/**
 * A population (populations@1; POPULATIONS.md): many like bodies, each a member, an entity declared as a row of a table in
 * each of the population's epochs, and lying on the entity axis of the population's tracks. It has no frame of its own.
 * Its entity is the population as a whole, a declared entity of the instance kind context, and `of` says what each member
 * is. Here each epoch's table is held to its form: the columns it gives (numbers among them, each other with its pair,
 * a junction's only where it joins, none of no name), each a static array in one chunk of member_count rows
 * (population.table); a track's entry is held against the epoch it names (checkEntry). Its values are held when they are
 * read (package.js, PopulationReader), and the population is held where nothing of any of it is wrong. The tools'
 * validator holds the same (PopulationDomain).
 */
export class PopulationDomain extends Domain {
  static KIND = "population";
  static CAPABILITY = NAMES.domain_capability.population;
  static ELEMENTS = {}; // its members lie on its tracks' entity axis, which is no domain's element axis
  // Each column over [entity], but a seam's, over [entity, end, xyz]: two places of three numbers after its rows.
  static STATICS = Object.fromEntries(Object.entries(NAMES.population_columns).map(([role, dtype]) => [role, { dtype, axes: NAMES.population_column_axes[role] ?? ["entity"], rows: (epoch) => epoch.member_count, required: role === "numbers", code: "population.table", words: `column ${role}`, ...(own(NAMES.population_column_axes, role) ? { tail: [NAMES.seam_ends, 3] } : {}) }]));
  static PLACED = "a declared entity of the instance kind context";

  constructor(data, at, scope) {
    super(data, at, scope);
    this.frame = null; // a population has no frame of its own
    /** Each epoch whose table gives what it should, by id: its columns' forms are then held, and its values read. */
    this.shaped = new Set();
  }

  static sound(data, entities, frames, time) {
    const entity = typeof data.entity_id === "string" && entities.declared(data.entity_id) ? entities.get(data.entity_id) : null;
    const good = isObject(entity) && entity.instance_kind === "context" && isObject(data.of) && isNamespaced(data.of.type) && isText(data.of.label);
    return good && epochsInOrder(data.epochs, time, (epoch) => isWhole(ownValue(epoch, "member_count")) && epoch.member_count >= 1 && epoch.member_count <= NAMES.population_limit && isObject(epoch.arrays));
  }

  static wants() {
    return `a member_count from 1 to ${NAMES.population_limit.toLocaleString("en-US")} and its table's arrays (arrays); and of, what each member is: a type written <namespace>.<word> and a label in words (a population has no frame of its own)`;
  }

  checkEpochs() {
    const { add, file } = this.scope, joining = own(this.data, "joins");
    for (const [k, epoch] of this.data.epochs.entries()) {
      const at = `${this.at}.epochs[${k}].arrays`, named = epoch.arrays, roles = Object.keys(named), what = `the epoch ${JSON.stringify(epoch.epoch_id)} of the population ${JSON.stringify(this.id)}`;
      const stray = roles.filter((role) => !own(NAMES.population_columns, role));
      const unpaired = [...NAMES.population_pairs, NAMES.seam_pair].filter(([a, b]) => own(named, a) !== own(named, b)), wrong = [];
      if (stray.length) wrong.push(`gives ${stray.map((role) => JSON.stringify(role)).join(", ")}, which is no column of a table (${Object.keys(NAMES.population_columns).join(", ")})`);
      if (!own(named, "numbers")) wrong.push("gives no numbers");
      if (unpaired.length) wrong.push(`gives ${unpaired.map(([a, b]) => `one of ${a} and ${b} without the other`).join(" and ")}`);
      // A large sheet's junctions (answer 10): their columns in a population that joins, and each of its ends given
      // exactly one way, its column or its constant on the domain.
      const junction = NAMES.junction_columns.filter((role) => own(named, role));
      if (junction.length && !joining) wrong.push(`gives ${junction.join(", ")}, which only a population of junctions gives (one that says joins)`);
      for (const [end, constant] of joining ? Object.entries(NAMES.junction_ends) : []) {
        if (own(named, end) === own(this.data, constant)) wrong.push(`gives the end ${end} of its junctions ${own(named, end) ? "both by its column and by" : "neither by its column nor by"} ${constant}: one way`);
      }
      for (const words of wrong) add("population.table", `${file}: ${what} ${words}.`, file, at);
      const arrays = this.checkStatics(epoch, k);
      this.statics.set(epoch.epoch_id, arrays);
      if (!wrong.length) this.shaped.add(epoch.epoch_id);
    }
  }

  /**
   * A population of junctions (a large sheet's, answer 10), once every domain of the view is read, in whatever order the
   * view lists them: `joins` names a population the view declares, not itself (one that is declared and not sound is said
   * of itself); a constant end (from_entity_id, to_entity_id) is given only where it joins, and names a declared entity,
   * not a member. Each is population.table. Where both populations are held, every number of its `from` and `to` columns
   * is held to be a number of the population it joins when their tables are read (package.js, PopulationReader.verifyJoins:
   * `this.joined` names it here, where it is a sound population). The tools' validator holds the same (check_joins).
   */
  checkJoins(domains, declared, entities) {
    const { add, file } = this.scope, data = this.data, what = `the population ${JSON.stringify(this.id)}`;
    const constants = Object.values(NAMES.junction_ends).filter((key) => own(data, key));
    this.joined = null;
    if (!own(data, "joins")) {
      const given = [...constants, ...(own(data, NAMES.seam_origin) ? [NAMES.seam_origin] : [])];
      if (given.length) add("population.table", `${file}: ${what} gives ${given.join(", ")}, which only a population of junctions gives (one that says joins).`, file, this.at);
      return;
    }
    const name = data.joins, joined = typeof name === "string" ? domains.get(name) : undefined;
    if (!(isId(name) && name !== this.id && (joined instanceof PopulationDomain || declared.has(name)))) add("population.table", `${file}: ${what} joins ${JSON.stringify(name)}: a population of junctions joins another population the view declares.`, file, `${this.at}.joins`);
    else if (joined instanceof PopulationDomain) this.joined = name;
    const known = (id) => (entities instanceof Known ? entities.declared(id) : entities.has(id));
    for (const key of constants) if (!(typeof data[key] === "string" && known(data[key]))) add("population.table", `${file}: ${what} gives ${key} ${JSON.stringify(data[key])}, which is no declared entity: a constant end of its junctions is one declared entity.`, file, `${this.at}.${key}`);
  }

  /**
   * A population of junctions that gives seams (revision 2.0, step 6), once every surface's faces are held (checkFaces):
   * their places are in the frame of the surface whose faces are the members of the population it joins (the lead, 9
   * December 2026), so some surface's epoch names that population as its face_population; and they carry the origin it
   * states once, seam_origin, given where an epoch's table gives seam and only there (agreed by the lead, 9 December 2026).
   * population.table. The frame is not judged where the population it joins is not sound (said of it, or of the joins),
   * nor where a surface's face_population is wrong (said of the surface: one fault, one code). The tools' validator holds
   * the same (check_seams).
   */
  checkSeams(domains) {
    if (!own(this.data, "joins")) return; // a seam_origin there is said with the constant ends (checkJoins)
    const { add, file } = this.scope, data = this.data, what = `the population ${JSON.stringify(this.id)}`, key = NAMES.seam_origin;
    const seams = [...this.epochs.values()].some((epoch) => own(epoch.arrays, NAMES.seam_pair[0]));
    if (seams !== own(data, key)) return add("population.table", `${file}: ${what} ${seams ? "gives seams and no seam_origin" : "gives seam_origin and no seam"}: the origin its seams carry is given where its tables give seams, and there only.`, file, `${this.at}.${key}`);
    if (!seams) return;
    origin(add, data[key], file, `${this.at}.${key}`);
    const name = this.joined;
    if (name === null) return;
    const given = [];
    for (const domain of domains.values()) if (domain instanceof SurfaceDomain) domain.data.epochs.forEach((epoch, k) => own(epoch, "face_population") && given.push([domain, k]));
    if (given.some(([domain, k]) => !domain.faceEpochs.has(k))) return;
    if (!given.some(([domain, k]) => domain.faceEpochs.get(k).name === name)) add("population.table", `${file}: ${what} gives seams, whose places are in the frame of the surface whose faces are the members of ${JSON.stringify(name)}, and no surface's faces are.`, file, `${this.at}.joins`);
  }

  /** A population's track's entry against the epoch it names: one of the population's, holding the entry's segment
   *  (`support`, undefined where it cannot be read), and each of its arrays with the epoch's member_count places along
   *  entity. The epoch, or null with the problem said (population.track). The tools' validator holds the same. */
  checkEntry(track, item, support) {
    const { add, index, file } = this.scope, named = ownValue(item.entry, "topology_epoch"), epoch = typeof named === "string" ? this.epochs.get(named) : undefined;
    if (!epoch) return add("population.track", `${file}: the track ${JSON.stringify(item.track)} names the epoch ${JSON.stringify(named)} for ${JSON.stringify(item.segment)}, which its population ${JSON.stringify(this.id)} does not have (${JSON.stringify([...this.epochs.keys()])}).`, file, `${item.at}.topology_epoch`), null;
    if (support && !insideEpoch(support, epoch)) return add("population.track", `${file}: the segment ${JSON.stringify(item.segment)} of the track ${JSON.stringify(item.track)} runs from ${support.start_s} to ${support.end_s}${support.end_inclusive ? "" : " (its end excluded)"}, outside its epoch ${JSON.stringify(epoch.epoch_id)}.`, file, `${item.at}.topology_epoch`), null;
    for (const [role, id] of Object.entries(item.arrays)) {
      const places = index.arrays[id].shape[1];
      if (places !== epoch.member_count) return add("population.track", `${file}: the array ${JSON.stringify(id)} of the track ${JSON.stringify(item.track)} has ${places} places along entity in ${JSON.stringify(item.segment)}, and its epoch ${JSON.stringify(epoch.epoch_id)} has ${epoch.member_count} members.`, file, `${item.at}.arrays.${role}`), null;
    }
    return epoch;
  }
}

/**
 * What is wrong with a summary's `where`, as [code, words], or null: a box of a frame the view declares (or world), its low
 * and high three numbers each, the low below the high in each part; or one category of a categorical quantity of the
 * population, a number its categories name; each with its kind's fields and nothing more. A number of JSON that is not
 * finite is value.finite, and nothing more is said of it. The tools' validator holds the same (where_problem).
 */
function whereProblem(where, population, tracks, frames) {
  const kind = isObject(where) ? where.kind : undefined, fields = typeof kind === "string" ? ownValue(NAMES.summary_where, kind) : undefined;
  if (!fields || Object.keys(where).length !== fields.length + 1 || !fields.every((key) => own(where, key))) return ["quantity.summary", `narrows it by a where that is not ${Object.entries(NAMES.summary_where).map(([k, f]) => `a ${k} (${f.join(", ")})`).join(" or ")}, and nothing more`];
  if (kind === "box") {
    const corners = [where.low, where.high], three = corners.every((corner) => Array.isArray(corner) && corner.length === 3 && corner.every((item) => numberKind(item)));
    if (three && corners.some((corner) => corner.some((item) => numberKind(item) === "infinite"))) return ["value.finite", "narrows it by a box with a number that is not finite"];
    const frame = where.frame_id;
    if (!(typeof frame === "string" && (frame === "world" || frames.has(frame)))) return ["quantity.summary", `narrows it by a box in ${JSON.stringify(frame)}, no frame of the view`];
    if (!(three && [0, 1, 2].every((c) => where.low[c] < where.high[c]))) return ["quantity.summary", "narrows it by a box whose low and high are not three numbers each, the low below the high in each"];
    return null;
  }
  const track = typeof where.track_id === "string" ? tracks.get(where.track_id)?.track : undefined, quantity = isObject(track) ? quantityOf(track) : {};
  const names = quantity.role === "categorical" ? quantity.categories : undefined;
  if (!(isObject(track) && track.population_id === population && !own(track, "entity_ids") && isObject(names))) return ["quantity.summary", `narrows it by the category of ${JSON.stringify(where.track_id)}, which is no categorical quantity of the population ${JSON.stringify(population)}`];
  if (!(isWhole(where.value) && own(names, String(where.value)))) return ["quantity.summary", `narrows it by the category ${JSON.stringify(where.value)}, which is no number ${JSON.stringify(where.track_id)} names`];
  return null;
}

/**
 * What is wrong with a distribution's bins, its quantity's members, as [code, words], or null: each gives low and high,
 * two numbers, half open [low, high), each low below its high, in order and not overlapping (no low below the high of the
 * bin before it); a number that is not finite is value.finite. Members the quantity does not list as the contract does are
 * said by its own check (quantity.field). The tools' validator holds the same (bins_problem).
 */
function binsProblem(quantity) {
  const members = quantity.members;
  if (own(quantity, "members") && listedMembers(quantity) === null) return null;
  if (!Array.isArray(members)) return ["quantity.summary", "is a distribution, whose bins are its quantity's members"];
  const edges = members.map((member) => NAMES.bin_keys.map((key) => member[key]));
  if (!edges.every((pair) => pair.every((item) => numberKind(item)))) return ["quantity.summary", "is a distribution, each of whose bins gives low and high"];
  if (edges.some((pair) => pair.some((item) => numberKind(item) === "infinite"))) return ["value.finite", "is a distribution with a bin's edge that is not finite"];
  const bad = edges.findIndex(([low, high], k) => !(low < high) || (k > 0 && low < edges[k - 1][1]));
  return bad < 0 ? null : ["quantity.summary", `is a distribution whose bin ${JSON.stringify(members[bad].member_id)} is [${edges[bad][0]}, ${edges[bad][1]}): each bin's low below its high, the bins in order and not overlapping`];
}

/**
 * What is wrong with a summary recorded over a population (revision 2.0, step 5; POPULATIONS.md, "Summaries", with answer
 * 11), as [code, words], or null, held in this order: an object of the contract's keys; a population the view declares,
 * by its declaration; a quantity of that population's own entity alone, on its entities; a statistic of the table; the
 * quantity of the population it is of, where the statistic needs one (all but a count), one number for each member; q, a
 * quantile's alone, from 0 to 1; its `where`; and a distribution's bins, or, of any other statistic, one number (no
 * members, no components, no category). Its numbers are the run's: no validator works one out again from the members' rows.
 * The tools' validator holds the same (summary_problem).
 */
function summaryProblem(track, view, tracks, frames) {
  const quantity = quantityOf(track), summary = quantity.summary;
  if (!(isObject(summary) && Object.keys(summary).every((key) => NAMES.summary_keys.includes(key)))) return ["quantity.summary", `gives a summary that is not an object of ${NAMES.summary_keys.join(", ")}`];
  const declared = new Map(listOf(view, "domains").filter((item) => isObject(item) && item.kind === "population" && isId(item.domain_id)).map((item) => [item.domain_id, item]));
  const name = summary.population_id, population = typeof name === "string" ? declared.get(name) : undefined;
  if (!population) return ["quantity.summary", `summarises ${JSON.stringify(name)}, which is no population the view declares`];
  // An entity not given is null, as the tools' validator reads it (dict.get).
  const ownEntity = population.entity_id ?? null;
  if (!(Array.isArray(track.entity_ids) && track.entity_ids.length === 1 && track.entity_ids[0] === ownEntity && (own(track, "association") ? track.association : "entity") === "entity")) return ["quantity.summary", `is not a quantity of the population's own entity ${JSON.stringify(ownEntity)} alone`];
  const statistic = summary.statistic, spec = typeof statistic === "string" ? ownValue(NAMES.summary_statistics, statistic) : undefined;
  if (!spec) return ["quantity.summary", `gives the statistic ${JSON.stringify(statistic)}, none of ${Object.keys(NAMES.summary_statistics).join(", ")}`];
  if (spec.of_track !== own(summary, "of_track_id")) return ["quantity.summary", `is a ${statistic}, which ${spec.of_track ? "names the quantity it is of (of_track_id)" : "names no quantity it is of"}`];
  if (spec.of_track) {
    const named = summary.of_track_id, of = typeof named === "string" ? tracks.get(named)?.track : undefined, theirs = isObject(of) ? quantityOf(of) : {};
    const one = !own(theirs, "components") && !own(theirs, "members") && theirs.role !== "categorical";
    // What else is wrong with that track (both its entities and its population, or a quantity not on its entities) is said
    // by its own check (population.track), and nothing more here.
    if (!(isObject(of) && of.kind === "quantity" && of.population_id === name && one)) return ["quantity.summary", `is of ${JSON.stringify(named)}, which is no quantity of one number for each member of ${JSON.stringify(name)}`];
  }
  if ((statistic === "quantile") !== own(summary, "q")) return ["quantity.summary", "gives q where it is a quantile, and only there"];
  if (own(summary, "q")) {
    const kind = numberKind(summary.q);
    if (kind === "infinite") return ["value.finite", "gives a q that is not finite"];
    if (kind === null || !(summary.q >= 0 && summary.q <= 1)) return ["quantity.summary", "gives a q that is not a number from 0 to 1"];
  }
  if (own(summary, "where")) {
    const found = whereProblem(summary.where, name, tracks, frames);
    if (found) return found;
  }
  if (statistic === "distribution") return binsProblem(quantity);
  if (own(quantity, "members") || own(quantity, "components") || quantity.role === "categorical") return ["quantity.summary", `is a ${statistic}, one number: no members, components or category`];
  return null;
}

/**
 * What is wrong with a track that names a population (POPULATIONS.md, "A track of a population"), in words, or null: it
 * gives no entity_ids beside it; it names a population the view declares; its kind is one a population's track may be (a
 * quantity on its entities); and a pose gives the frame its poses are in and no frames (rule 18's one exception, answer
 * 9). The tools' validator holds the same (population_track_wrong).
 */
function populationTrackWrong(track, populations) {
  const named = track.population_id, kind = track.kind;
  if (own(track, "entity_ids")) return "gives both entity_ids and population_id: exactly one";
  if (!(typeof named === "string" && populations.has(named))) return `names the population ${JSON.stringify(named)}, which the view does not declare`;
  if (!NAMES.population_tracks.includes(kind) || (kind === "quantity" && (own(track, "association") ? track.association : "entity") !== "entity")) return `is a ${kind} track${kind === "quantity" ? " that does not lie on its entities" : ""}: a population's track is one of ${NAMES.population_tracks.join(", ")}, a quantity on its entities`;
  if (kind === "rigid_pose" && !(isId(track.parent_frame_id) && !own(track, "frame_ids"))) return "is a pose of a population: it gives the frame its poses are in (parent_frame_id) and no frame_ids, since it drives no frame";
  return null;
}

/**
 * What is wrong with how a population's shape is placed (POPULATIONS.md, "A shape of a population"), in words, or null: no
 * static position; exactly one of a position track and a pose track; a heading glyph's direction track, and a direction
 * track only where its kind may follow one (a form with an axis); each track it names a declared track of its kind of the
 * shape's population, in the shape's frame (a pose's poses given in it). A track expressed in a frame that is not declared
 * is said once, of the track. `tracks`: the view's, by id, as checkView reads them. The tools' validator holds the same
 * (population_shape_placed).
 */
function populationShapePlaced(shape, tracks, frames) {
  const population = shape.population_id, frame = shape.frame_id;
  const follows = (key, kind, where) => {
    const track = typeof shape[key] === "string" ? tracks.get(shape[key])?.track : undefined;
    if (!(isObject(track) && track.kind === kind && track.population_id === population && !own(track, "entity_ids"))) return false;
    const said = track[where];
    return said === frame || !(typeof said === "string" && (said === "world" || frames.has(said)));
  };
  if (own(shape, "position")) return "gives a position: a population's shape stands where its track places each member";
  const placed = ["position_track_id", "pose_track_id"].filter((key) => own(shape, key));
  if (placed.length !== 1) return "is placed by exactly one of a position track (position_track_id) and a pose track (pose_track_id) of its population";
  const byPosition = placed[0] === "position_track_id";
  if (!(byPosition ? follows("position_track_id", "position", "frame_id") : follows("pose_track_id", "rigid_pose", "parent_frame_id"))) return `is placed by ${JSON.stringify(shape[placed[0]])}, which is not a ${byPosition ? "position" : "pose"} track of the population ${JSON.stringify(population)} in the shape's frame`;
  const turned = SHAPES[shape.kind].fields.includes("axis") || shape.kind === "heading_glyph";
  if (own(shape, "direction_track_id") && !turned) return `follows a direction track, and a ${shape.kind} has no axis to turn to it`;
  if (shape.kind === "heading_glyph" && !own(shape, "direction_track_id")) return "is a heading glyph, which follows a direction track of its population";
  if (own(shape, "direction_track_id") && !follows("direction_track_id", "direction", "frame_id")) return `follows ${JSON.stringify(shape.direction_track_id)}, which is not a direction track of the population ${JSON.stringify(population)} in the shape's frame`;
  return null;
}

/**
 * A shape of a population (revision 2.0, step 5), in this order, so that one fault gives one code: it gives no entity_id
 * beside its population_id, names a population the view declares, and is of a kind that is drawn for each member
 * (population.shape); its id, its frame, its kind's dimensions and see_through, as any shape's (representation.field);
 * how it is placed (populationShapePlaced: population.shape); the norm of each of its unit vectors (unit.norm); its
 * kind's rule across its dimensions (representation.field); its origin. Returns whether it can be drawn. The tools'
 * validator holds the same (check_population_shape).
 */
function checkPopulationShape(add, shape, at, tracks, frames, populations, seen, file) {
  const named = shape.population_id;
  let wrong = null;
  if (own(shape, "entity_id")) wrong = "gives both entity_id and population_id: exactly one";
  else if (!(typeof named === "string" && populations.has(named))) wrong = `names the population ${JSON.stringify(named)}, which the view does not declare`;
  else if (!NAMES.population_shapes.includes(shape.kind)) wrong = `is of the kind ${JSON.stringify(shape.kind)}: a population's shape is one of ${NAMES.population_shapes.join(", ")}, drawn for each member`;
  if (wrong) return add("population.shape", `${file}: the shape at ${at} ${wrong}.`, file, at), false;
  let good = isId(shape.representation_id) && !seen.has(shape.representation_id) && typeof shape.frame_id === "string" && (frames.has(shape.frame_id) || shape.frame_id === "world");
  if (good) {
    seen.add(shape.representation_id);
    good = SHAPES[shape.kind].fields.every((key) => RULES[DIMENSIONS[key]](ownValue(shape, key)));
  }
  if (good && own(shape, "see_through")) good = SHAPES[shape.kind].inside && typeof shape.see_through === "boolean";
  if (!good) return add("representation.field", `${file}: the shape at ${at} of a population needs an id of its own, a declared frame, its kind's dimensions (${SHAPES[shape.kind].fields.map((key) => `${key}: ${RULE_WORDS[DIMENSIONS[key]]}`).join("; ")}) and see_through, where it is given, true or false on a shape with an inside.`, file, at), false;
  const placed = populationShapePlaced(shape, tracks, frames);
  if (placed) return add("population.shape", `${file}: the shape ${JSON.stringify(shape.representation_id)} of a population ${placed}.`, file, at), false;
  const spec = SHAPES[shape.kind], name = shape.representation_id;
  const units = spec.fields.filter((key) => DIMENSIONS[key] === "unit").map((key) => unit(add, shape[key], 3, file, `${at}.${key}`, `the ${key} of the shape ${JSON.stringify(name)}`));
  if (units.every(Boolean) && spec.across !== null && !ACROSS[spec.across].holds(shape)) add("representation.field", `${file}: the ${shape.kind} ${JSON.stringify(name)} at ${at} needs ${ACROSS[spec.across].words}.`, file, at);
  origin(add, shape.origin, file, `${at}.origin`);
  return true;
}

/**
 * Each place of a run's view where an entity's id is taken, a member's too (revision 2.0, step 5), as [the id given, its
 * field]: a track's entity_ids, a shape's entity_id, the entity of a curve or of a surface, a relationship's two ends, a
 * field's entity (its medium), and what a declaration of detail applies to. A population's own entity and a surface's
 * face entities take a declared entity only. The tools' validator holds the same (entity_places).
 */
export function entityPlaces(view) {
  const out = [];
  for (const [t, track] of listOf(view, "tracks").entries()) for (const [k, item] of (isObject(track) && Array.isArray(track.entity_ids) ? track.entity_ids : []).entries()) out.push([item, `tracks[${t}].entity_ids[${k}]`]);
  for (const [r, shape] of listOf(view, "representations").entries()) if (own(shape, "entity_id")) out.push([shape.entity_id, `representations[${r}].entity_id`]);
  for (const [d, domain] of listOf(view, "domains").entries()) if (isObject(domain) && domain.kind !== "population" && own(domain, "entity_id")) out.push([domain.entity_id, `domains[${d}].entity_id`]);
  for (const [r, relation] of listOf(view, "relationships").entries()) for (const key of ["from", "to"]) if (own(relation, key)) out.push([relation[key], `relationships[${r}].${key}`]);
  for (const [f, field] of listOf(view, "fields").entries()) if (own(field, "entity_id")) out.push([field.entity_id, `fields[${f}].entity_id`]);
  const detail = isObject(view.detail) ? view.detail : {};
  for (const name of Object.keys(NAMES.detail)) {
    for (const [k, entry] of listOf(detail, name).entries()) {
      const named = isObject(entry) && isObject(entry.applies_to) ? entry.applies_to.entities : null;
      for (const [i, item] of (Array.isArray(named) ? named : []).entries()) out.push([item, `detail.${name}[${k}].applies_to.entities[${i}]`]);
    }
  }
  return out;
}

/** Each event's entities, as [the id given, its field] (event_places). */
export const eventPlaces = (events) => events.flatMap((event, e) => (isObject(event) && Array.isArray(event.entity_ids) ? event.entity_ids.map((item, k) => [item, `events[${e}].entity_ids[${k}]`]) : []));

/**
 * The ids of a member's form at places that take an entity's id, held as entity.id (answer 7): [[field, words]] of each
 * that does not write its number the one way (`held` null: what can be said from the JSON alone), or, given `held` (the
 * held populations' readers, by id, each with `find(number)`), of each whose number stands in no table of its held
 * population. The tools' validator says both at once (check_member_ids).
 */
export function memberIdsWrong(places, populations, held = null) {
  const out = [];
  for (const [value, field] of places) {
    const named = populationOf(value, populations);
    if (named === null) continue;
    const number = memberNumber(value.slice(named.length + NAMES.member_mark.length));
    if (held === null && number === null) out.push([field, `names ${JSON.stringify(value)}, a member of the population ${JSON.stringify(named)} by its form, and does not write its number the one way: the decimal digits of a uint32, with no sign and no leading zero but 0's own`]);
    else if (held !== null && number !== null && held.has(named) && !held.get(named).find(number)) out.push([field, `names the member ${JSON.stringify(value)}, whose number stands in no table of its population`]);
  }
  return out;
}

/** The kinds of domain this reader reads, by their `kind`: a later kind is one class above and one entry here. */
export const DOMAINS = Object.freeze({ [CurveDomain.KIND]: CurveDomain, [SurfaceDomain.KIND]: SurfaceDomain, [PopulationDomain.KIND]: PopulationDomain });
if (JSON.stringify(Object.keys(DOMAINS).sort()) !== JSON.stringify([...NAMES.domain_kinds].sort())) throw new Error(`the kinds of domain with a class (${Object.keys(DOMAINS).join(", ")}) are not the name table's (${NAMES.domain_kinds.join(", ")})`);
/** Each element axis of every kind: { kind, spec }, its kind's class and its entry of the kind's ELEMENTS. */
const ELEMENT_AXES = Object.freeze(Object.fromEntries(Object.values(DOMAINS).flatMap((Kind) => Object.entries(Kind.ELEMENTS).map(([axis, spec]) => [axis, { kind: Kind, spec }]))));
/** The elements of an axis in words: a curve's points; a track's entities. */
const elementsWords = (axis) => (own(ELEMENT_AXES, axis) ? ELEMENT_AXES[axis].spec.words : "its entities");

// ---------------------------------------------------------------- fields given by a rule (revision 2.0, step 3)

/** The capabilities a field needs of its reader, decided by its declaration alone, sound or not: field_rule@1 wherever
 *  one of its epochs gives the key `rule`, and field_grid@1 wherever one gives the key `grid`, whatever they give. The
 *  tools' validator holds the same (field_needs). */
export function fieldNeeds(field) {
  const epochs = ownValue(field, "epochs"), listed = Array.isArray(epochs) ? epochs.filter(isObject) : [];
  return [...(listed.some((epoch) => own(epoch, "rule")) ? [NAMES.field_rule_capability] : []), ...(listed.some((epoch) => own(epoch, "grid")) ? [NAMES.field_grid_capability] : [])].sort();
}

/** What a rule's value is as a number: "finite", "infinite" (a number of JSON too large for 64 bits), or null (no number:
 *  true and false are none). */
const numberKind = (value) => (typeof value === "number" ? (Number.isFinite(value) ? "finite" : "infinite") : null);
// Every field of a rule's forms, and of its region's kinds, in the table's order: a field of another form, or of another
// kind, is no field of this one.
const RULE_FIELDS = Object.freeze([...new Set(Object.values(NAMES.rule_forms).flatMap((spec) => Object.keys(spec.fields)))]);
const REGION_FIELDS = Object.freeze([...new Set(Object.values(NAMES.region_kinds).flat())]);
// What the quantity of a field does not give: a sign is not a field's; sampled_from is said of a quantity of an entity; a
// summary of a population's. Nor is a field a category. A vector field (`components`) is field_vector@1's, proposed and
// not designed, and is refused by that name. Members are a grid's alone: a rule gives one number at a place.
const FIELD_NOT = Object.freeze(["directed", "sampled_from", "summary"]);

/**
 * What is wrong with an epoch's grid (FIELDS.md, "An epoch given on a grid"), each [code, words], in the order the tools'
 * validator holds it (grid_problems): a key a grid does not give; its shape, three whole numbers from 1 with fewer values
 * than the limit; its low corner, three numbers; its spacing, three numbers above 0; values_at, cell or node; between,
 * on nodes only and then sample_only or linear; basis in words, with linear only; arrays, whose one key may be present,
 * an array's id. A number of JSON that is not finite is value.finite, and nothing more of it is held.
 */
export function gridProblems(grid) {
  if (!isObject(grid)) return [["field.grid", "is not an object"]];
  const out = [];
  const stray = Object.keys(grid).filter((key) => !NAMES.grid_keys.includes(key));
  if (stray.length) out.push(["field.grid", `gives ${stray.join(", ")}, which a grid does not give`]);
  const shape = ownValue(grid, "shape");
  if (!(Array.isArray(shape) && shape.length === 3 && shape.every((n) => isWhole(n) && n >= 1))) out.push(["field.grid", "has no shape of three whole numbers from 1 (x, y and z)"]);
  else if (shape[0] * shape[1] * shape[2] >= NAMES.grid_limits.values) out.push(["field.grid", `has ${(shape[0] * shape[1] * shape[2]).toLocaleString("en-US")} values, and a grid has fewer than ${NAMES.grid_limits.values.toLocaleString("en-US")}`]);
  for (const [name, positive] of [["low", false], ["spacing", true]]) {
    const wrong = numbersWrong(ownValue(grid, name), "triple", name);
    if (wrong) out.push(wrong[0] === "field.rule" ? ["field.grid", wrong[1]] : wrong);
    else if (positive && !grid[name].every((n) => n > 0)) out.push(["field.grid", `has a ${name} that is not above 0 along every axis`]);
  }
  const at = ownValue(grid, "values_at");
  if (!NAMES.grid_values_at.includes(at)) out.push(["field.grid", `gives its values at ${pyRepr(at)}, not at a ${NAMES.grid_values_at.join(" or a ")}`]);
  const between = ownValue(grid, "between"), basis = ownValue(grid, "basis");
  if (at === "node" && !NAMES.grid_between.includes(between)) out.push(["field.grid", `gives its values at nodes and the field between them as ${pyRepr(between)}, not one of ${NAMES.grid_between.join(", ")}`]);
  else if (at === "cell" && own(grid, "between")) out.push(["field.grid", "gives its values for cells and says what lies between nodes"]);
  if (between === "linear" && at === "node" && !isText(basis)) out.push(["field.grid", "is linear between its nodes and gives no basis in words"]);
  else if (own(grid, "basis") && !(between === "linear" && at === "node")) out.push(["field.grid", "gives a basis, which only a grid linear between its nodes has"]);
  const arrays = own(grid, "arrays") ? grid.arrays : {};
  if (!(isObject(arrays) && Object.keys(arrays).every((key) => NAMES.grid_statics.includes(key) && isId(arrays[key])))) out.push(["field.grid", `gives arrays that are not ${NAMES.grid_statics.join(" and ")}, an array's id`]);
  return out;
}

/** A value as Python's repr writes it in the tools' validator's words: a string in single quotes, null as None. */
const pyRepr = (value) => (value === undefined || value === null ? "None" : typeof value === "string" ? `'${value}'` : JSON.stringify(value));

/** What is wrong with a rule's number, or its three numbers (`kind`: "number", "triple" or "unit"), as [code, words], or
 *  null: as the tools' validator says it (numbers_wrong). */
function numbersWrong(value, kind, what) {
  if (kind === "number") {
    const found = numberKind(value);
    if (found === null) return ["field.rule", `its ${what} is not a number`];
    return found === "infinite" ? ["value.finite", `its ${what} is not finite`] : null;
  }
  if (!(Array.isArray(value) && value.length === 3 && value.every((item) => numberKind(item) !== null))) return ["field.rule", `its ${what} is not three numbers`];
  if (value.some((item) => numberKind(item) === "infinite")) return ["value.finite", `its ${what} holds a number that is not finite`];
  const bound = NAMES.unit_norm_bound.json;
  if (kind === "unit" && Math.abs(norm(value) - 1) > bound) return ["unit.norm", `its ${what} has the norm ${norm(value)}, further from 1 than ${bound}`];
  return null;
}

/**
 * What is wrong with an epoch's rule, each [code, words], in this order: its form, a field of another form, each of its
 * form's fields; its region's kind, a field of another kind, each corner of a box, and a box whose low is not below its
 * high in every part (held only where its six numbers are finite). Its origin is its caller's (origin.kind). The tools'
 * validator holds the same, in the same order (rule_problems).
 */
export function ruleProblems(rule) {
  if (!isObject(rule)) return [["field.rule", "is not an object"]];
  const out = [], form = ownValue(rule, "form"), spec = typeof form === "string" ? ownValue(NAMES.rule_forms, form) ?? null : null;
  if (spec === null) out.push(["field.rule", `is of the form ${JSON.stringify(form)}, not one of ${Object.keys(NAMES.rule_forms).join(", ")}`]);
  else {
    const stray = RULE_FIELDS.filter((name) => own(rule, name) && !own(spec.fields, name));
    if (stray.length) out.push(["field.rule", `is a ${form} and gives ${stray.join(", ")}, of another form`]);
    for (const [name, kind] of Object.entries(spec.fields)) {
      const wrong = numbersWrong(ownValue(rule, name), kind, name);
      if (wrong) out.push(wrong);
    }
  }
  const region = ownValue(rule, "region"), kind = isObject(region) ? ownValue(region, "kind") : null;
  if (!(typeof kind === "string" && own(NAMES.region_kinds, kind))) return [...out, ["field.rule", `has no region of the kind ${Object.keys(NAMES.region_kinds).join(" or ")}`]];
  const stray = REGION_FIELDS.filter((name) => own(region, name) && !NAMES.region_kinds[kind].includes(name));
  if (stray.length) out.push(["field.rule", `has a region ${kind} that gives ${stray.join(", ")}`]);
  const corners = NAMES.region_kinds[kind].map((name) => {
    const wrong = numbersWrong(ownValue(region, name), "triple", `region's ${name}`);
    if (wrong) out.push(wrong);
    return wrong ? null : region[name];
  });
  if (corners.length && corners.every((corner) => corner !== null) && !corners[0].every((low, k) => low < corners[1][k])) out.push(["field.rule", "has a box whose low is not below its high in every part"]);
  return out;
}

/**
 * The fields of a view (FIELDS.md), each in the order the tools' validator holds them (check_fields): the capability it
 * needs (capability.undeclared); its id, label, entity and frame (field.field); its quantity, held by the code that holds
 * a quantity track's (quantitySound: quantity.field), and what a field given by a rule does not give (field.field); its
 * epochs, held as a domain's are (epochsInOrder), each giving exactly one of rule and grid, a grid not read yet
 * (field.epoch); the rule of each epoch that gives a rule alone (ruleProblems; its origin, origin.kind). Returns
 * { declared, sound }: each field with an id of its own, by id; and the fields with nothing wrong, by id, which the
 * reader evaluates (fields.js).
 */
function checkFields(add, view, entities, frames, file, time, required) {
  const declared = new Map(), sound = new Map();
  for (const [f, field] of listOf(view, "fields").entries()) {
    const at = `fields[${f}]`;
    for (const need of fieldNeeds(field)) if (!required.has(need)) add("capability.undeclared", `${file}: the field at ${at} has an epoch given ${need === NAMES.field_rule_capability ? "by a rule" : "on a grid"}, which needs ${need}, and the run does not require it.`, file, at);
    if (!(isObject(field) && isId(field.field_id) && !declared.has(field.field_id))) {
      add("field.field", `${file}: the field at ${at} has no id of its own among the view's fields.`, file, at);
      continue;
    }
    const name = field.field_id;
    let good = true;
    declared.set(name, field);
    const placed = typeof field.entity_id === "string" && entities.has(field.entity_id) && typeof field.frame_id === "string" && (field.frame_id === "world" || frames.has(field.frame_id));
    if (!(isText(field.label) && placed)) {
      add("field.field", `${file}: the field ${JSON.stringify(name)} needs a label in words, a declared entity (its medium) and a declared frame or world.`, file, at);
      good = false;
    }
    const quantity = ownValue(field, "quantity");
    if (!quantitySound(quantity)) {
      add("quantity.field", `${file}: the quantity of the field ${JSON.stringify(name)} ${QUANTITY_WORDS}.`, file, `${at}.quantity`);
      good = false;
    }
    const given = FIELD_NOT.filter((key) => own(quantity, key));
    if (isObject(quantity) && quantity.role === "categorical") given.push("the role categorical");
    const epochs = ownValue(field, "epochs"), listed = Array.isArray(epochs) ? epochs.filter(isObject) : [];
    if (own(quantity, "members") && listed.some((epoch) => own(epoch, "rule"))) given.push("members, and an epoch given by a rule, which gives one number at a place");
    if (given.length) {
      add("field.field", `${file}: the quantity of the field ${JSON.stringify(name)} gives ${given.join(", ")}: a field is a number at a place, or its members' numbers on a grid, in its unit.`, file, `${at}.quantity`);
      good = false;
    }
    if (own(quantity, "components")) {
      add("field.field", `${file}: the quantity of the field ${JSON.stringify(name)} gives components: a vector field is ${NAMES.field_vector_capability}'s, which is proposed and not designed, and this reader does not read it.`, file, `${at}.quantity`);
      good = false;
    }
    if (!epochsInOrder(epochs, time)) {
      add("field.epoch", `${file}: the epochs of the field ${JSON.stringify(name)} are not a list of at least one in time order inside the run with no gap and no overlap, each with an id of its own, start_s and end_s (null: the run's end, the last only), as a domain's are.`, file, `${at}.epochs`);
      good = false;
    }
    for (const [k, epoch] of (Array.isArray(epochs) ? epochs : []).entries()) {
      const here = `${at}.epochs[${k}]`;
      if (!isObject(epoch)) continue; // said of the epochs, above
      const ways = NAMES.field_ways.filter((way) => own(epoch, way));
      if (ways.length !== 1) {
        add("field.epoch", `${file}: the epoch at ${here} gives ${ways.length ? "both" : "neither"} of rule and grid: exactly one.`, file, here);
        good = false;
        continue;
      }
      if (ways[0] === "grid") {
        for (const [code, words] of gridProblems(epoch.grid)) {
          add(code, `${file}: the grid of the epoch at ${here} ${words}.`, file, `${here}.grid`);
          good = false;
        }
        continue;
      }
      const rule = epoch.rule;
      for (const [code, words] of ruleProblems(rule)) {
        add(code, `${file}: the rule of the epoch at ${here} ${words}.`, file, `${here}.rule`);
        good = false;
      }
      if (isObject(rule)) {
        origin(add, rule.origin, file, `${here}.rule.origin`);
        good = good && isObject(rule.origin) && NAMES.origins.includes(rule.origin.kind);
      }
    }
    if (good) sound.set(name, field);
  }
  return { declared, sound };
}

/**
 * Each quantity's sampled_from (FIELDS.md, "The field as a body met it"): an object whose field_id names a declared field
 * whose quantity's unit is the quantity's, word for word; on a quantity that is one number on each of its track's
 * entities (no category, no vector, no members). Said as field.field. Whether the values recorded are the field's is held
 * by neither validator. `tracks` is checkView's, `fields` the declared ones.
 */
function checkSampled(add, view, tracks, fields, file) {
  for (const [t, track] of listOf(view, "tracks").entries()) {
    const quantity = isObject(track) && typeof track.track_id === "string" && tracks.get(track.track_id)?.track === track ? quantityOf(track) : {};
    if (!own(quantity, "sampled_from")) continue;
    const at = `tracks[${t}].quantity.sampled_from`, name = JSON.stringify(track.track_id), given = quantity.sampled_from;
    const named = isObject(given) ? ownValue(given, "field_id") : null, field = typeof named === "string" ? fields.get(named) : undefined;
    if (!field) {
      add("field.field", `${file}: the quantity of the track ${name} is sampled_from ${JSON.stringify(given)}, which names no declared field (field_id).`, file, at);
      continue;
    }
    const one = (own(track, "association") ? track.association : "entity") === "entity" && quantity.role !== "categorical";
    if (!(one && !own(quantity, "components") && !own(quantity, "members"))) add("field.field", `${file}: the quantity of the track ${name} is sampled_from a field, and is not one number on each of its track's entities.`, file, at);
    const theirs = isObject(field.quantity) ? field.quantity.unit : null;
    if (isText(quantity.unit) && isText(theirs) && quantity.unit !== theirs) add("field.field", `${file}: the quantity of the track ${name} is in ${JSON.stringify(quantity.unit)}, and the field ${JSON.stringify(named)} it is sampled_from in ${JSON.stringify(theirs)}.`, file, at);
  }
}

// ---------------------------------------------------------------- fields given on a grid (revision 2.0, step 6)

/** A grid's values along z, y and x, as its arrays hold them: its shape the other way round. */
export const gridCells = (grid) => [...grid.shape].reverse();
/** The values along z, y and x of a level of `factor`: each axis's divided by it, rounded up. */
export const levelShape = (cells, factor) => cells.map((n) => Math.ceil(n / factor));
const product = (list) => list.reduce((total, n) => total * n, 1);

/**
 * The form of a grid's present mask (FIELDS.md, "An epoch given on a grid"), as the tools' validator holds it before it
 * reads its values (check_present): declared, named once, a static uint8 array over [z, y, x] of the grid's cells, no
 * map, no time bounds, in one chunk or cut into bricks. Said as field.grid; one named twice as array.shared. Whether it
 * holds only 0 and 1 is held where it is read (RunView.verify). Returns whether its form is sound.
 */
function presentForm({ add, index, used, file }, key, cells, where, what) {
  if (index.broken.has(key)) return false;
  const d = index.arrays[key];
  if (!d) return add("field.grid", `${file}: ${what} names the array ${JSON.stringify(key)}, which is not declared.`, file, where), false;
  if (used.has(key)) return add("array.shared", `${file}: the array ${JSON.stringify(key)} is named by ${used.get(key)} and by ${where}.`, file, where), false;
  used.set(key, where);
  const fits = d.dtype === "uint8" && d.axes.join(",") === NAMES.grid_axes.join(",") && d.shape.join(",") === cells.join(",") && !(own(d, "index_maps") && Object.keys(d.index_maps).length) && (own(d, "bricks") || d.chunks.length === 1);
  const timed = d.chunks.some((chunk) => own(chunk, "time_min_s") || own(chunk, "time_max_s"));
  if (!fits || timed) return add("field.grid", `${file}: the array ${JSON.stringify(key)} is ${d.dtype} ${JSON.stringify(d.axes)} ${JSON.stringify(d.shape)} in ${d.chunks.length} chunks; ${what} is a static uint8 array over ${JSON.stringify(NAMES.grid_axes)} of ${JSON.stringify(cells)}, with no map and no time bounds, in one chunk or cut into bricks.`, file, where), false;
  return true;
}

/** Whether a level's array is declared and of the form wanted: dtype, axes, shape, no map (level_fits). */
function levelFits(index, key, dtype, axes, shape) {
  const d = typeof key === "string" ? index.arrays[key] : undefined;
  return Boolean(d) && d.dtype === dtype && d.axes.join(",") === axes.join(",") && d.shape.join(",") === shape.join(",") && !(own(d, "index_maps") && Object.keys(d.index_maps).length);
}

/**
 * The form of an entry's levels (FIELDS.md, "The samples"; answer 4), as the tools' validator holds it (level_forms): a
 * list, each {factor, value, validity}, the factors 2, 4, 8 and so on (field.level); each array declared, of the level's
 * shape and the dtype of level 0, its values with its field's members, with no map, named once (track.array,
 * array.shared). Held at the first level that is not so, and no further. Returns each level whose form is sound, as
 * { factor, value, validity, shape }; a level's values are a scale's (ranged) from then on.
 */
function levelForms({ add, index, used, file, ranged }, item, cells, per) {
  const { entry, at, track: name, segment } = item, levels = entry.levels, out = [];
  if (!Array.isArray(levels)) return add("field.level", `${file}: the field track ${JSON.stringify(name)} gives levels in ${JSON.stringify(segment)} that are not a list of levels.`, file, `${at}.levels`), out;
  const d0 = index.arrays[item.arrays.value], rows = d0.shape[0], many = d0.axes[d0.axes.length - 1] === MEMBER_AXIS;
  for (const [j, level] of levels.entries()) {
    const here = `${at}.levels[${j}]`, factor = NAMES.level_factor ** (j + 1);
    const good = isObject(level) && Object.keys(level).sort().join(",") === "factor,validity,value";
    if (!(good && isWhole(level.factor) && level.factor === factor)) return add("field.level", `${file}: the field track ${JSON.stringify(name)} gives a level at ${j} that is not {factor, value, validity} with the factor ${factor}.`, file, here), out;
    const shape = levelShape(cells, factor);
    const wanted = { value: [d0.dtype, ["sample", ...NAMES.grid_axes, ...(many ? [MEMBER_AXIS] : [])], [rows, ...shape, ...(many ? [per] : [])]], validity: ["uint8", ["sample", ...NAMES.grid_axes], [rows, ...shape]] };
    for (const [role, [kind, axes, size]] of Object.entries(wanted)) {
      const key = level[role], where = `${here}.${role}`;
      if (typeof key === "string" && index.broken.has(key)) return out;
      if (!levelFits(index, key, kind, axes, size)) return add("track.array", `${file}: the field track ${JSON.stringify(name)} names ${JSON.stringify(key)} as the ${role} of its level of factor ${factor} in ${JSON.stringify(segment)}, which is not a declared ${kind} array over ${JSON.stringify(axes)} of ${JSON.stringify(size)} with no map.`, file, where), out;
      if (used.has(key)) return add("array.shared", `${file}: the array ${JSON.stringify(key)} is named by ${used.get(key)} and by ${where}.`, file, where), out;
      used.set(key, where);
    }
    ranged.add(level.value);
    out.push({ factor, value: level.value, validity: level.validity, shape, at: here });
  }
  return out;
}

/**
 * The fields given on a grid, as the tools' validator holds them before it reads their values (check_on_fields): each
 * grid epoch's present mask (presentForm); each field's track: its field declared, and no other track of it
 * (track.field), its one entity the field's (track.field); each of its entries: an epoch of its field given on a grid
 * that holds the entry's segment (track.epoch), its arrays of the grid's cells and its field's members (track.array), and
 * the form of its levels (levelForms); each array that gives bricks and is named where none may be (chunk.brick); and the
 * bytes of the run's fields over all levels (size.cap). Returns what the reader reads of them, and what RunView.verify
 * holds of their values: { presents, entries }, each entry held, with its field, its epoch, its grid's cells, its
 * members' number, its arrays and its levels. A field that is not sound is said of the field, and its track is not held.
 */
/** The arrays a view names in a role that may give bricks, whether or not what names them is sound: each field track's
 *  values and mask, each of its levels' values and mask, and each grid's present mask (the tools' may_give_bricks). */
function mayGiveBricks(view) {
  const out = new Set();
  // The name table's roles: a grid's static mask, a field track's arrays, a level's arrays.
  const statics = NAMES.grid_statics.filter((role) => NAMES.bricked_roles.includes(role)), own = ["value", "validity"].filter((role) => NAMES.bricked_roles.includes(role));
  const leveled = NAMES.bricked_roles.filter((role) => role.startsWith("level ")).map((role) => role.slice(6));
  for (const field of Array.isArray(view.fields) ? view.fields : []) {
    for (const epoch of isObject(field) && Array.isArray(field.epochs) ? field.epochs : []) {
      const arrays = isObject(epoch) && isObject(epoch.grid) ? epoch.grid.arrays : null;
      for (const role of isObject(arrays) ? statics : []) if (typeof arrays[role] === "string") out.add(arrays[role]);
    }
  }
  for (const track of Array.isArray(view.tracks) ? view.tracks : []) {
    if (!(isObject(track) && track.kind === "field")) continue;
    for (const entry of Array.isArray(track.segments) ? track.segments : []) {
      const items = isObject(entry) ? [[entry.arrays, own], ...(Array.isArray(entry.levels) ? entry.levels.map((level) => [level, leveled]) : [])] : [];
      for (const [item, roles] of items) for (const role of roles) if (isObject(item) && typeof item[role] === "string") out.add(item[role]);
    }
  }
  return out;
}

/** The bytes of a run's fields as their descriptors declare them (F3 of the search): each sound field's present masks, and
 *  each field track's entries' arrays and their levels' arrays, each array once, of those the index holds. */
function fieldsDeclared(index, declared, sound, tracks) {
  const keys = new Set();
  for (const name of sound.keys()) {
    for (const epoch of declared.get(name).epochs) if (isObject(epoch.grid) && isObject(epoch.grid.arrays)) keys.add(epoch.grid.arrays.present);
  }
  for (const [, read] of tracks) {
    const track = read.track, entries = track.kind === "field" && Array.isArray(track.segments) ? track.segments : [];
    for (const entry of entries) {
      if (!isObject(entry)) continue;
      if (isObject(entry.arrays)) for (const value of Object.values(entry.arrays)) if (typeof value === "string") keys.add(value);
      for (const level of Array.isArray(entry.levels) ? entry.levels : []) if (isObject(level)) for (const role of ["value", "validity"]) keys.add(level[role]);
    }
  }
  let bytes = 0;
  for (const key of keys) if (typeof key === "string" && own(index.arrays, key)) bytes += product(index.arrays[key].shape) * DTYPES[index.arrays[key].dtype];
  return bytes;
}

function checkOnFields(ctx, view, tracks, grids, declared, sound, entities, supports) {
  const { add, index, used, file } = ctx;
  const presents = new Map(), okBricks = mayGiveBricks(view), entries = [];
  // The bytes the run's fields declare, from the descriptors alone, said before any mask or row of them is read (F3 of
  // the search, agreed by the lead on 10 December 2026; the tools' validator's fields_declared): over the limit, nothing
  // of the fields is read.
  const bytes = fieldsDeclared(index, declared, sound, tracks);
  if (bytes > NAMES.grid_limits.fields) {
    add("size.cap", `${file}: the run's fields over all levels, with their masks, are ${bytes.toLocaleString("en-US")} bytes, over the limit of ${NAMES.grid_limits.fields.toLocaleString("en-US")}.`, file, "fields");
    return { presents, entries };
  }
  let total = 0;
  for (const name of [...sound.keys()].sort()) {
    const field = declared.get(name);
    for (const [k, epoch] of field.epochs.entries()) {
      if (!isObject(epoch.grid)) continue;
      const key = own(epoch.grid, "arrays") ? ownValue(epoch.grid.arrays, "present") : undefined;
      if (key === undefined) {
        presents.set(`${name}\n${epoch.epoch_id}`, { form: true, key: null });
        continue;
      }
      const f = (Array.isArray(view.fields) ? view.fields : []).findIndex((item) => isObject(item) && item.field_id === name);
      const form = presentForm(ctx, key, gridCells(epoch.grid), `fields[${Math.max(f, 0)}].epochs[${k}].grid.arrays.present`, `the present mask of the epoch ${pyRepr(epoch.epoch_id)} of the field ${pyRepr(name)}`);
      presents.set(`${name}\n${epoch.epoch_id}`, { form, key });
      okBricks.add(key);
      if (index.arrays[key] && index.arrays[key].axes.join(",") === NAMES.grid_axes.join(",")) total += product(index.arrays[key].shape);
    }
  }
  const held = new Set(), samples = new Map();
  for (const [name, read] of tracks) {
    const track = read.track;
    if (track.kind !== "field" || !isId(track.field_id)) continue;
    const named = track.field_id, at = read.at;
    if (!declared.has(named)) {
      add("track.field", `${file}: the field track ${JSON.stringify(name)} names the field ${JSON.stringify(named)}, which is not declared.`, file, `${at}.field_id`);
      continue;
    }
    if (samples.has(named)) {
      add("track.field", `${file}: the field track ${JSON.stringify(name)} names the field ${JSON.stringify(named)}, whose samples are on the track ${JSON.stringify(samples.get(named))}: a field's samples are on one track.`, file, `${at}.field_id`);
      continue;
    }
    samples.set(named, name);
    if (!sound.has(named)) continue; // what is wrong with the field is said of it
    const medium = declared.get(named).entity_id, ids = track.entity_ids;
    if (!(Array.isArray(ids) && ids.every((id) => typeof id === "string" && entities.has(id)))) continue; // said as track.entity
    if (!(ids.length === 1 && ids[0] === medium)) {
      add("track.field", `${file}: the field track ${JSON.stringify(name)} gives the entities ${JSON.stringify(ids)}: a field's track is of its field's one entity, [${JSON.stringify(medium)}].`, file, `${at}.entity_ids`);
      continue;
    }
    held.add(name);
  }
  for (const item of grids) {
    const name = item.track, track = tracks.get(name).track;
    if (!held.has(name) || !item.complete) continue;
    const field = declared.get(track.field_id), { entry, at, segment } = item, named = entry.topology_epoch;
    const epoch = field.epochs.find((one) => isObject(one.grid) && typeof named === "string" && one.epoch_id === named);
    if (!epoch) {
      add("track.epoch", `${file}: the field track ${JSON.stringify(name)} names the epoch ${JSON.stringify(named)} for ${JSON.stringify(segment)}, which is not an epoch of its field given on a grid.`, file, `${at}.topology_epoch`);
      continue;
    }
    const support = supports.get(`${track.stream_id}\n${segment}`);
    if (support && !insideEpoch(support, epoch)) {
      add("track.epoch", `${file}: the field track ${JSON.stringify(name)} runs in ${JSON.stringify(segment)} from ${support.start_s} to ${support.end_s}, outside its epoch ${JSON.stringify(named)}.`, file, `${at}.topology_epoch`);
      continue;
    }
    const cells = gridCells(epoch.grid), members = listedMembers(field.quantity), per = members ? members.length : 1;
    const rows = index.arrays[item.arrays.value].shape[0];
    const wrong = Object.entries(item.arrays).find(([role, key]) => index.arrays[key].shape.join(",") !== [rows, ...cells, ...(members && role === "value" ? [per] : [])].join(","));
    if (wrong) {
      add("track.array", `${file}: the field track ${JSON.stringify(name)} holds ${JSON.stringify(index.arrays[wrong[1]].shape)} in the array ${JSON.stringify(wrong[1])} (${wrong[0]}) in ${JSON.stringify(segment)}, and its epoch ${JSON.stringify(named)} is a grid of ${JSON.stringify(cells)}.`, file, `${at}.arrays.${wrong[0]}`);
      continue;
    }
    for (const key of Object.values(item.arrays)) {
      okBricks.add(key);
      total += product(index.arrays[key].shape) * DTYPES[index.arrays[key].dtype];
    }
    const levels = own(entry, "levels") ? levelForms(ctx, item, cells, per) : [];
    for (const level of levels) {
      for (const key of [level.value, level.validity]) {
        okBricks.add(key);
        total += product(index.arrays[key].shape) * DTYPES[index.arrays[key].dtype];
      }
    }
    entries.push({ track: name, field: track.field_id, segment, epoch: epoch.epoch_id, grid: epoch.grid, cells, per, arrays: item.arrays, levels, at, present: presents.get(`${track.field_id}\n${epoch.epoch_id}`) ?? { form: false, key: null }, timed: item.timed, sound: item.sound });
  }
  for (const key of used.keys()) {
    const d = index.arrays[key];
    if (d && own(d, "bricks") && !okBricks.has(key)) add("chunk.brick", `${file}: the array ${JSON.stringify(key)} gives bricks and is named by ${used.get(key)}, where an array gives none: only a field's values and mask, each level's and a grid's present mask give them.`, file, `arrays.${key}`);
  }
  if (total > NAMES.grid_limits.fields) add("size.cap", `${file}: the run's fields over all levels, with their masks, are ${total.toLocaleString("en-US")} bytes, over the limit of ${NAMES.grid_limits.fields.toLocaleString("en-US")}.`, file, "fields");
  return { presents, entries };
}

/**
 * The exchanges between bodies and a field (FIELDS.md, "An exchange between bodies and a field"), once the fields are
 * read (revision 2.0, step 6): each exchange's field declared (field.exchange); each entry an epoch of its field given on
 * a grid, a rule having no cells (field.exchange), holding the entry's segment (track.epoch); a mask (field.exchange); for
 * a population's members, its population's epoch (population.track); its arrays a cell over [sample, entity, slot], an
 * amount of the same with its field's members last where the field lists them, and a mask over [sample, entity], with at
 * least one slot (track.array). Returns { entries }, each entry so held, whose rows the whole check reads
 * (exchange_reader.js, verifyExchanges): the tools' validator holds the same (check_on_exchanges).
 */
function checkOnExchanges({ add, index, file }, view, tracks, exchanges, declared, sound, domains, supports) {
  const held = new Set(), entries = [];
  for (const [name, read] of tracks) {
    const track = read.track;
    if (track.kind !== "exchange" || exchangeAmountWrong(track)) continue;
    if (!declared.has(track.field_id)) {
      add("field.exchange", `${file}: the exchange track ${pyRepr(name)} names the field ${pyRepr(track.field_id)}, which is not declared.`, file, `${read.at}.field_id`);
      continue;
    }
    if (sound.has(track.field_id)) held.add(name); // what is wrong with the field is said of it
  }
  for (const item of exchanges) {
    const name = item.track, track = tracks.get(name).track;
    if (!held.has(name) || !item.complete) continue;
    const field = declared.get(track.field_id), { entry, at, segment, arrays } = item, named = ownValue(entry, "topology_epoch");
    const grids = field.epochs.filter((one) => isObject(one.grid));
    const epoch = grids.find((one) => typeof named === "string" && one.epoch_id === named);
    if (!epoch) {
      add("field.exchange", `${file}: the exchange track ${pyRepr(name)} names the epoch ${pyRepr(named)} for ${pyRepr(segment)}, which is not an epoch of its field given on a grid (${pyRepr(grids.map((one) => one.epoch_id).sort())}): an exchange is with a grid's cells, and a rule has none.`, file, `${at}.topology_epoch`);
      continue;
    }
    const support = supports.get(`${track.stream_id}\n${segment}`);
    if (support && !insideEpoch(support, epoch)) {
      add("track.epoch", `${file}: the exchange track ${pyRepr(name)} runs in ${pyRepr(segment)} from ${support.start_s} to ${support.end_s}, outside its epoch ${pyRepr(named)}.`, file, `${at}.topology_epoch`);
      continue;
    }
    if (!own(arrays, "validity")) {
      add("field.exchange", `${file}: the exchange track ${pyRepr(name)} gives no mask (arrays.validity) in ${pyRepr(segment)}: a segment's first row covers no time and is masked.`, file, `${at}.arrays`);
      continue;
    }
    let places, population = null, populationEpoch = null;
    if (item.population) {
      population = domains.get(track.population_id);
      if (!(population instanceof PopulationDomain)) continue; // a population that is not sound is said of the domain
      const wanted = ownValue(entry, "population_epoch"), found = typeof wanted === "string" ? population.epochs.get(wanted) : undefined;
      if (!found) {
        add("population.track", `${file}: the track ${pyRepr(name)} names the population's epoch ${pyRepr(wanted)} for ${pyRepr(segment)} (population_epoch), which its population ${pyRepr(population.id)} does not have (${pyRepr([...population.epochs.keys()].sort())}).`, file, `${at}.population_epoch`);
        continue;
      }
      if (support && !insideEpoch(support, found)) {
        add("population.track", `${file}: the segment ${pyRepr(segment)} of the track ${pyRepr(name)} runs from ${support.start_s} to ${support.end_s}${support.end_inclusive ? "" : " (its end excluded)"}, outside its population's epoch ${pyRepr(found.epoch_id)}.`, file, `${at}.population_epoch`);
        continue;
      }
      const count = found.member_count, wrong = Object.entries(arrays).find(([, key]) => index.arrays[key].shape[1] !== count);
      if (wrong) {
        add("population.track", `${file}: the array ${pyRepr(wrong[1])} of the track ${pyRepr(name)} has ${index.arrays[wrong[1]].shape[1]} places along entity in ${pyRepr(segment)}, and its population's epoch ${pyRepr(found.epoch_id)} has ${count} members.`, file, `${at}.arrays.${wrong[0]}`);
        continue;
      }
      places = count;
      populationEpoch = found.epoch_id;
    } else if (!item.sound) continue; // its entity_ids are not declared entities, each once (track.entity): B1, the review
    else places = track.entity_ids.length;
    const cells = gridCells(epoch.grid), count = product(cells), members = listedMembers(field.quantity), per = members ? members.length : 1;
    const rows = index.arrays[arrays.cell].shape[0], slots = index.arrays[arrays.cell].shape[2];
    const wants = { cell: [rows, places, slots], validity: [rows, places], amount: [rows, places, slots, ...(members ? [per] : [])] };
    const wrong = Object.entries(arrays).find(([role, key]) => index.arrays[key].shape.join(",") !== wants[role].join(","));
    if (slots < 1 || wrong) {
      const [role, key] = wrong ?? ["cell", arrays.cell];
      add("track.array", `${file}: the exchange track ${pyRepr(name)} holds ${pyRepr(index.arrays[key].shape)} in the array ${pyRepr(key)} (${role}) in ${pyRepr(segment)}; its cells are [rows, bodies, slots] with at least one slot, its amounts the same with its field's ${per} members last where the field lists them, and its mask [rows, bodies].`, file, `${at}.arrays.${role}`);
      continue;
    }
    entries.push({ track: name, field: track.field_id, segment, epoch: epoch.epoch_id, grid: epoch.grid, cells, count, per, places, slots, arrays, at, readable: item.readable, population: population ? population.id : null, populationEpoch, positive: track.amount.positive, unit: track.amount.unit, members });
  }
  return { entries };
}

/**
 * A run's view against its index. Returns what the reader builds from: { streams, tracks, frames, entities, lives,
 * shapes }, each a Map, or null where the view cannot be read at all. `example` says whether the package's manifest
 * carries `example`: its numbers are invented, and it uses none of the engine's own names.
 *   streams: id -> Map(segment id -> { segment, timeId } or null where its times cannot be read)
 *   tracks: id -> { track, entries: Map(segment id -> { arrays, policy, at } or null where it cannot be read), sound }
 *   lives: entity id -> its lifetime { birth_s, death_s }, for each entity that is sound
 *   fields: field id -> its declaration, for each field given by a rule with nothing wrong (revision 2.0, step 3)
 */
/**
 * Where the walk from the frame `name` up its declared parents stops: null where it reaches world, else [the parent it
 * stops at]: one not declared, or one it met before (a loop). One walk settles every frame on its path in `reach`, and a
 * walk that meets a settled frame takes its result, which is the walk's own (the tools' validator's reach_of): F5 of the
 * search, 10 December 2026 (each frame walked the whole chain, a chain's length squared).
 */
function reachOf(name, frames, reach) {
  const path = [], place = new Map();
  let here = name;
  while (!reach.has(here)) {
    place.set(here, path.length);
    path.push(here);
    const parent = frames.get(here).frame.parent_frame_id;
    if (parent === "world") {
      reach.set(here, null);
      break;
    }
    if (!frames.has(parent)) {
      reach.set(here, [parent]);
      break;
    }
    if (place.has(parent)) {
      const entry = place.get(parent);
      path.forEach((member, k) => reach.set(member, k >= entry ? [member] : [parent]));
      return reach.get(name);
    }
    here = parent;
  }
  const result = reach.get(here);
  for (const member of path) if (!reach.has(member)) reach.set(member, result);
  return reach.get(name);
}

export function checkView(add, view, index, file, runId, { example = false, asked = null, parameterIds = new Set(), given = null } = {}) {
  if (!isObject(view)) return add("view.field", `${file} is not a JSON object.`, file), null;
  if (view.format !== FORMATS.view) return add("view.format", `${file} gives the format ${JSON.stringify(view.format)}, not ${FORMATS.view}.${namedFormat(view.format)}`, file, "format"), null;
  checkVersion(add, view, file);
  if (view.run_id !== runId) add("view.run", `${file} gives the run ${JSON.stringify(view.run_id)}; the manifest names it for ${JSON.stringify(runId)}.`, file, "run_id");
  const kinds = { time: isObject, completion: isObject, coordinates: isObject, frames: Array.isArray, entities: Array.isArray, relationships: Array.isArray, representations: Array.isArray, domains: Array.isArray, fields: Array.isArray, streams: Array.isArray, tracks: Array.isArray, events: (value) => Array.isArray(value) || typeof value === "string", provenance: isObject, unavailable: Array.isArray, detail: isObject };
  for (const [key, is] of Object.entries(kinds)) if (!is(view[key])) add("view.field", `${file}: the section ${key} is missing or of the wrong type.`, file, key);
  checkCapabilities(add, view, file);
  // A capability the manifest requires, every run requires (section 5.6).
  if (Array.isArray(asked) && Array.isArray(view.required_capabilities)) {
    for (const name of asked) if (typeof name === "string" && !view.required_capabilities.includes(name)) add("capability.scope", `${MANIFEST_FILE} requires ${JSON.stringify(name)}, and the run ${JSON.stringify(runId)} does not (${file}): a package requires only what every run requires.`, MANIFEST_FILE, "required_capabilities");
  }
  const time = isObject(view.time) ? view.time : {};
  const timed = isNumber(time.start_s) && isNumber(time.end_s) && time.start_s <= time.end_s && isText(time.origin);
  if (!timed) add("view.time", `${file}: time gives start_s ${JSON.stringify(time.start_s)} and end_s ${JSON.stringify(time.end_s)} with its origin in words: two finite numbers in order.`, file, "time");
  const completion = isObject(view.completion) ? view.completion : {}, spans = completion.valid_intervals;
  let good = NAMES.completions.includes(completion.status) && Array.isArray(spans) && spans.every((span) => isObject(span) && isNumber(span.start_s) && isNumber(span.end_s) && span.start_s <= span.end_s);
  good = good && (!timed || spans.every((span) => time.start_s <= span.start_s && span.end_s <= time.end_s));
  good = good && (completion.status !== "complete" || (timed && spans.length === 1 && sameTime(spans[0].start_s, time.start_s) && sameTime(spans[0].end_s, time.end_s)));
  // A partial run has state somewhere; a failed one may have none. Either says in words why it has no more.
  good = good && (completion.status !== "partial" || spans.length >= 1);
  good = good && (completion.status === "complete" || isText(completion.reason));
  if (!good) add("view.completion", `${file}: completion gives a status of ${NAMES.completions.join(", ")} and its valid intervals inside the run's time; a complete run has the one interval of the whole run, a partial run at least one, and a partial or failed run its reason in words.`, file, "completion");
  // A segment lies inside the run's time and inside one of its valid intervals, where both can be read.
  const outside = (support) => timed && good && !(time.start_s <= support.start_s && support.end_s <= time.end_s && spans.some((span) => span.start_s <= support.start_s && support.end_s <= span.end_s));
  const coordinates = isObject(view.coordinates) ? view.coordinates : {};
  if (coordinates.handedness !== "right" || !NAMES.length_units.includes(coordinates.length_unit) || coordinates.quaternion_order !== NAMES.quaternion_order) add("view.coordinates", `${file}: coordinates are right-handed, in one of ${NAMES.length_units.join(", ")}, with quaternions as ${NAMES.quaternion_order}.`, file, "coordinates");
  checkDetail(add, view, file, { example, declared: parameterIds, given });
  if (!index) return null;

  const used = new Map();
  const required = new Set(listOf(view, "required_capabilities").filter((name) => typeof name === "string"));
  // A run whose index holds an array reads it as a binary resource (section 5.6).
  if (index.count > 0 && !required.has(NAMES.arrays_capability)) add("capability.undeclared", `${file}: the run's index holds ${index.count} arrays, which need ${NAMES.arrays_capability}, and the run does not require it.`, file, "required_capabilities");
  // An array whose descriptor gives bricks needs array_bricks@1, whatever it gives (revision 2.0, step 4).
  if (index.bricked > 0 && !required.has(NAMES.bricks_capability)) add("capability.undeclared", `${file}: ${index.bricked} arrays of the run's index give bricks, which need ${NAMES.bricks_capability}, and the run does not require it.`, file, "required_capabilities");
  const ranged = new Set(); // the arrays named where a scale is read from them (givesRange)

  // ---- streams
  const streams = new Map();
  for (const [s, stream] of (Array.isArray(view.streams) ? view.streams : []).entries()) {
    const at = `streams[${s}]`;
    if (!(isObject(stream) && isId(stream.stream_id) && !streams.has(stream.stream_id) && Array.isArray(stream.segments) && stream.segments.length)) {
      add("stream.id", `${file}: the stream at ${at} has no id of its own, or no segments.`, file, at);
      continue;
    }
    const segments = new Map();
    streams.set(stream.stream_id, segments);
    let last = null;
    for (const [g, segment] of stream.segments.entries()) {
      const here = `${at}.segments[${g}]`;
      if (!(isObject(segment) && isId(segment.segment_id) && !segments.has(segment.segment_id))) {
        add("stream.id", `${file}: the segment at ${here} has no id of its own in its stream.`, file, here);
        continue;
      }
      const name = segment.segment_id, support = segment.support;
      segments.set(name, null);
      if (!(isObject(support) && isNumber(support.start_s) && isNumber(support.end_s) && typeof support.end_inclusive === "boolean")) {
        add("view.field", `${file}: the segment ${JSON.stringify(name)} gives no support of start_s, end_s and end_inclusive.`, file, `${here}.support`);
        continue;
      }
      const role = segment.terminal_sample_role;
      if (role != null && (role !== "left_limit" || support.end_inclusive)) add("segment.role", `${file}: the segment ${JSON.stringify(name)} gives the terminal role ${JSON.stringify(role)} with end_inclusive ${support.end_inclusive}: a left-limit sample ends a segment that excludes its right end.`, file, here);
      if (outside(support)) add("segment.outside", `${file}: the segment ${JSON.stringify(name)} runs from ${support.start_s} to ${support.end_s}, which is not inside the run's time and inside one of its valid intervals.`, file, `${here}.support`);
      const key = segment.time, d = typeof key === "string" ? index.arrays[key] : null;
      if (index.broken.has(key)) continue;
      if (!d || d.dtype !== "float64" || d.shape.length !== 1 || d.shape[0] < 1) {
        add("segment.time", `${file}: the segment ${JSON.stringify(name)} names the time array ${JSON.stringify(key)}, which is not a declared array of one axis of 64-bit numbers.`, file, `${here}.time`);
        continue;
      }
      if (used.has(key)) {
        add("array.shared", `${file}: the array ${JSON.stringify(key)} is named by ${used.get(key)} and by ${here}.`, file, `${here}.time`);
        continue;
      }
      used.set(key, here);
      if (!index.sound.has(key)) continue;
      if (last && (support.start_s < last.end || (support.start_s === last.end && last.inclusive))) add("segment.order", `${file}: the segment ${JSON.stringify(name)} starts at ${support.start_s}, before the segment ahead of it ends.`, file, here);
      last = { end: support.end_s, inclusive: support.end_inclusive };
      segments.set(name, { segment, timeId: key, at: here });
    }
  }

  // ---- tracks
  // The ids of the declared entities, and (revision 2.0, step 5) every id of a member's form for a declared population.
  // An entity whose id is past the limit is refused where it is declared and stands here neither: a track that names it
  // names no declared entity, is said once (track.entity, which quotes no entity) and its rows are not read (D3 of the
  // lead's check of af190ff14, 11 December 2026: each wrong row of a track on it quoted the id).
  const populations = declaredPopulations(view);
  const declared = new Known((Array.isArray(view.entities) ? view.entities : []).filter((entity) => isObject(entity) && typeof entity.id === "string" && withinIdLimit(entity.id)).map((entity) => [entity.id, entity]), populations);
  const tracks = new Map();
  const points = []; // each entry of a track on a curve's points, held with the curve's domain below
  const members = []; // each entry of a track of a population, held with the population below
  const grids = []; // each entry of a field's track, held with the fields below (revision 2.0, step 6)
  const exchanges = []; // each entry of an exchange, held with the fields below (revision 2.0, step 6)
  for (const [t, track] of (Array.isArray(view.tracks) ? view.tracks : []).entries()) {
    const at = `tracks[${t}]`;
    if (!(isObject(track) && isId(track.track_id) && !tracks.has(track.track_id))) {
      add("track.id", `${file}: the track at ${at} has no id of its own.`, file, at);
      continue;
    }
    const name = track.track_id, kind = track.kind;
    const read = { track, entries: new Map(), sound: false, at };
    tracks.set(name, read);
    if (!NAMES.track_kinds.includes(kind) || !own(TRACKS, kind)) {
      add("track.kind", `${file}: the track ${JSON.stringify(name)} is of the kind ${JSON.stringify(kind)}, which ${NAMES.track_kinds.includes(kind) ? "is a kind this reader does not read yet" : "is not a kind of this contract"}.`, file, `${at}.kind`);
      continue;
    }
    for (const need of trackNeeds(track)) if (!required.has(need)) add("capability.undeclared", `${file}: the track ${JSON.stringify(name)} needs ${need}, which the run does not require.`, file, `${at}.kind`);
    origin(add, track.origin, file, `${at}.origin`);
    const base = elementAxis(track), listed = !membersWrong(track); // a track whose members cannot be had has no rows read
    let ids = track.entity_ids;
    // A track of a population (revision 2.0, step 5): its members lie on its entity axis, as many as its entry's epoch has.
    const populated = own(track, "population_id");
    if (populated) {
      const wrong = populationTrackWrong(track, populations);
      if (wrong) {
        add("population.track", `${file}: the track ${JSON.stringify(name)} ${wrong}.`, file, at);
        continue; // not read on: one fault, one code
      }
      ids = null;
    } else if (!(Array.isArray(ids) && ids.length && ids.every((id) => declared.has(id)) && new Set(ids).size === ids.length)) {
      add("track.entity", `${file}: the track ${JSON.stringify(name)} does not name declared entities, each once.`, file, `${at}.entity_ids`);
      ids = null;
    }
    if (kind === "phase") {
      if (track.unit !== "rad" || track.unwrapped !== true) add("track.field", `${file}: a phase track is in rad and unwrapped; ${JSON.stringify(name)} says unit ${JSON.stringify(track.unit)}, unwrapped ${JSON.stringify(track.unwrapped)}.`, file, at);
      if (!isText(track.zero_definition)) add("track.field", `${file}: the phase track ${JSON.stringify(name)} does not say where its zero is.`, file, `${at}.zero_definition`);
      const words = track.direction_words;
      if (words != null && !(isObject(words) && ["positive", "negative", "seen_from"].every((key) => isText(words[key])))) add("track.field", `${file}: direction_words gives positive, negative and seen_from, each in words.`, file, `${at}.direction_words`);
    }
    if (kind === "quantity") {
      // The quantity object, held by the code that holds a field's (quantitySound), and where its values lie.
      let ok = quantitySound(track.quantity);
      const said = own(track, "association") ? track.association : "entity";
      ok = ok && typeof said === "string" && Object.hasOwn(NAMES.quantity_associations, said);
      if (!ok) add("quantity.field", `${file}: the quantity of the track ${JSON.stringify(name)} gives its meaning and its unit in words, a role of ${NAMES.quantity_roles.join(", ")} and where it lies (${Object.keys(NAMES.quantity_associations).join(" or ")}); a category names each of its numbers, and a vector (not a category) its components ${JSON.stringify(NAMES.component_axes.xyz)} and its basis frame; a quantity of numbers its members, where it lists them, as a list of at least one, each a member_id once and a label in words; and how it is signed, where it says, as one of ${NAMES.directions.join(", ")}, on a quantity of numbers (not a category or a vector).`, file, `${at}.quantity`);
    }
    // A track on a domain's elements names the domain's one entity and where it lies (its domain, or the track whose
    // elements it shares).
    const by = liesOn(track).by;
    if (by !== undefined && !(Array.isArray(track.entity_ids) && track.entity_ids.length === 1 && isId(ownValue(track, by)))) add("track.field", `${file}: the ${kind} track ${JSON.stringify(name)} on ${elementsWords(base)} names their one entity and where they lie (${by}); it gives ${JSON.stringify(track.entity_ids)} and ${JSON.stringify(ownValue(track, by))}.`, file, at);
    if (kind === "curve") {
      // A curve says what its material coordinate s is: a length along the curve as it was made (with a unit of
      // length), a number from 0 to 1, or the point's place in its epoch.
      const material = track.material;
      if (!(isObject(material) && NAMES.material_coordinates.includes(material.coordinate) && (material.coordinate !== "reference_arc_length" || NAMES.length_units.includes(material.unit)))) add("track.field", `${file}: the curve track ${JSON.stringify(name)} says what its material coordinate is (${NAMES.material_coordinates.join(", ")}), with a unit of ${NAMES.length_units.join(", ")} for a reference arc length.`, file, `${at}.material`);
    }
    if (kind === "rigid_pose" && !populated) {
      // The frames a pose drives, one for each of its entities and in their order, all under one parent. A population's
      // pose drives none (populationTrackWrong holds it).
      if (!(isId(track.parent_frame_id) && poseFrames(track))) add("track.field", `${file}: the pose track ${JSON.stringify(name)} gives its parent frame (parent_frame_id) and the frame each of its ${Array.isArray(track.entity_ids) ? track.entity_ids.length : 0} entities drives (frame_ids), each once and in the entities' order.`, file, at);
    }
    if ((kind === "position" || kind === "direction") && !isId(track.frame_id)) add("track.field", `${file}: the ${kind} track ${JSON.stringify(name)} names no frame (frame_id) its values are expressed in.`, file, `${at}.frame_id`);
    // A field's track names its field by an id; the rest is held with the fields below (revision 2.0, step 6).
    if (kind === "field" && !isId(track.field_id)) add("track.field", `${file}: the field track ${JSON.stringify(name)} names no field by an id (field_id): it gives ${JSON.stringify(track.field_id)}.`, file, at);
    // An exchange names its field and says what its amounts are; the rest is held with the fields below (step 6).
    const exchangeWrong = kind === "exchange" ? exchangeAmountWrong(track) : null;
    if (exchangeWrong) add("field.exchange", `${file}: the exchange track ${pyRepr(name)} ${exchangeWrong}.`, file, at);
    if (!Array.isArray(track.segments)) add("track.field", `${file}: the track ${JSON.stringify(name)} gives no list of entries (segments), one for each segment of its stream it has data in.`, file, `${at}.segments`);
    const segments = typeof track.stream_id === "string" ? streams.get(track.stream_id) : undefined;
    if (!segments) {
      add("track.stream", `${file}: the track ${JSON.stringify(name)} is on the stream ${JSON.stringify(track.stream_id)}, which is not declared.`, file, `${at}.stream_id`);
      continue;
    }
    read.sound = ids !== null || populated;
    if (populated) read.population = track.population_id;
    // A field's members are its field's, where the field lists them (revision 2.0, step 6).
    const fieldMembers = kind === "field" || kind === "exchange" ? listedMembers(fieldDeclared(view, track)?.quantity) : null;
    const holds = kind === "field" ? fieldRoles(fieldMembers) : kind === "exchange" ? exchangeRoles(fieldMembers) : TRACKS[kind](track);
    for (const [g, entry] of (Array.isArray(track.segments) ? track.segments : []).entries()) {
      const here = `${at}.segments[${g}]`, segment = isObject(entry) ? entry.segment_id : null;
      if (!segments.has(segment) || read.entries.has(segment)) {
        add("track.segment", `${file}: the track ${JSON.stringify(name)} gives an entry for the segment ${JSON.stringify(segment)}, which its stream does not have, or has already.`, file, here);
        continue;
      }
      read.entries.set(segment, null);
      const named = isObject(entry.arrays) ? entry.arrays : {};
      if (own(entry, "support") || own(named, "time")) add("track.field", `${file}: the track ${JSON.stringify(name)} gives a support or a time array of its own for ${JSON.stringify(segment)}: the stream's segment states both, once.`, file, here);
      const timed = segments.get(segment);
      const samples = timed ? index.arrays[timed.timeId].shape[0] : null;
      const arrays = {};
      let fits = true;
      // A validity mask: one value for each sampled element (an entity, or a point of a curve), 0 or 1.
      const roles = own(named, "validity") ? { ...holds.arrays, validity: { axes: kind === "field" ? [...NAMES.grid_axes] : [base], dtypes: ["uint8"] } } : holds.arrays;
      for (const [role, want] of Object.entries(roles)) {
        const key = ownValue(named, role), d = typeof key === "string" ? index.arrays[key] : null, where = `${here}.arrays.${role}`;
        if (index.broken.has(key)) {
          fits = false;
          continue;
        }
        if (!d) {
          add("track.array", `${file}: the track ${JSON.stringify(name)} names the array ${JSON.stringify(key)} as its ${role} in ${JSON.stringify(segment)}, which is not declared.`, file, where);
          fits = false;
          continue;
        }
        if (givesRange(track, role)) ranged.add(key); // named where a scale is read from it, whether or not it fits
        if (used.has(key)) {
          add("array.shared", `${file}: the array ${JSON.stringify(key)} is named by ${used.get(key)} and by ${where}.`, file, where);
          fits = false;
          continue;
        }
        used.set(key, where);
        const components = NAMES.component_axes;
        // The number of a curve's points is its epoch's, held with the epochs (below), and so is a population's members': null here.
        const counts = [samples ?? d.shape[0], ...want.axes.map((axis) => (populated && axis === "entity" ? null : axisLength(axis, track, ids)))];
        // Whether the array fits its role with `rows` samples.
        const shapedWith = (rows) => {
          let shaped = want.dtypes.includes(d.dtype) && d.axes.length === want.axes.length + 1 && d.axes[0] === "sample" && want.axes.every((axis, k) => d.axes[k + 1] === axis) && [rows, ...counts.slice(1)].every((count, k) => count === null || count === d.shape[k]);
          // A component axis lists its components by name, in the contract's order: x, y, z (and w); an element axis lists
          // the ids of its elements where the arrays list them (a curve's points), and is not mapped where its epoch lists
          // them; a member axis is not mapped, as its quantity lists its members.
          shaped = shaped && want.axes.every((axis) => !own(components, axis) || JSON.stringify(ownValue(d.index_maps, axis)) === JSON.stringify(components[axis]));
          shaped = shaped && want.axes.every((axis) => !own(ELEMENT_AXES, axis) || (ELEMENT_AXES[axis].spec.ids === null ? Array.isArray(ownValue(d.index_maps, axis)) : !own(d.index_maps, axis)));
          shaped = shaped && want.axes.every((axis) => !NAMES.grid_axes.includes(axis) || !own(d.index_maps, axis));
          shaped = shaped && !own(d.index_maps, NAMES.slot_axis);
          return shaped && want.axes.every((axis) => axis !== MEMBER_AXIS || !own(d.index_maps, axis));
        };
        if (!shapedWith(counts[0])) {
          const wide = d.dtype === "float32" && !want.dtypes.includes("float32") ? " 32-bit coordinates are not read yet: they need a stated error budget." : "";
          const named = want.axes.filter((axis) => own(components, axis)).map((axis) => `, its ${axis} axis mapped to ${JSON.stringify(components[axis])}`).join("") + want.axes.filter((axis) => own(ELEMENT_AXES, axis)).map((axis) => (ELEMENT_AXES[axis].spec.ids === null ? `, its ${axis} axis mapped to the ids of ${elementsWords(axis)}` : `, its ${axis} axis not mapped (its epoch lists their ids)`)).join("") + (want.axes.includes(MEMBER_AXIS) ? `, its ${MEMBER_AXIS} axis not mapped (its quantity lists its members)` : "");
          add("track.array", `${file}: the array ${JSON.stringify(key)} is ${d.dtype} ${JSON.stringify(d.axes)} ${JSON.stringify(d.shape)}; the ${role} of the ${kind} track ${JSON.stringify(name)} in ${JSON.stringify(segment)} is ${want.dtypes.join(" or ")} over sample, ${want.axes.join(", ")} with ${counts[0]} samples${named}.${wide}`, file, where, samples !== null && shapedWith(d.shape[0]) ? { rowsOf: `${track.stream_id}\n${segment}` } : null);
          fits = false;
          continue;
        }
        if (!index.sound.has(key)) fits = false;
        arrays[role] = key;
      }
      // One policy for each array of the track, under the array's name: `value`, or a pose's `position` and `orientation`.
      const policy = isObject(entry.interpolation) ? entry.interpolation : {};
      const wrong = Object.entries(holds.policies).find(([role, allowed]) => !allowed.includes(policy[role]));
      if (wrong) {
        add("track.interpolation", `${file}: the ${kind} track ${JSON.stringify(name)} gives the interpolation ${JSON.stringify(policy[wrong[0]])} for its ${wrong[0]} in ${JSON.stringify(segment)}; it may use ${wrong[1].join(", ")}.`, file, `${here}.interpolation`);
        fits = false;
      } else if (Object.keys(holds.policies).some((role) => INTERPOLATED.includes(policy[role])) && !(isNumber(policy.max_gap_s) && policy.max_gap_s > 0 && isText(policy.basis))) {
        add("track.interpolation", `${file}: the track ${JSON.stringify(name)} interpolates in ${JSON.stringify(segment)} and gives no largest gap (max_gap_s) with its basis.`, file, `${here}.interpolation`);
        fits = false;
      }
      if (kind === "field") grids.push({ track: name, segment, entry, arrays, complete: Object.keys(arrays).length === Object.keys(roles).length, at: here, timed: Boolean(timed), sound: ids !== null });
      if (kind === "exchange") exchanges.push({ track: name, segment, entry, arrays, complete: Object.keys(arrays).length === Object.keys(roles).length, at: here, readable: fits && listed && Boolean(timed), population: populated, sound: populated || ids !== null });
      else if (populated) members.push({ track: name, segment, entry, arrays, complete: Object.keys(arrays).length === Object.keys(roles).length, at: here });
      else if (base !== "entity") points.push({ track: name, segment, entry, arrays, complete: Object.keys(arrays).length === Object.keys(roles).length, at: here });
      if (fits && listed && timed) read.entries.set(segment, { arrays, policy, at: here });
    }
  }

  // ---- frames
  const frames = new Map();
  const listed = Array.isArray(view.frames) ? view.frames : [], reach = new Map(), quoted = new Map();
  for (const [f, frame] of listed.entries()) {
    if (!(isObject(frame) && isId(frame.frame_id) && frame.frame_id !== "world" && !frames.has(frame.frame_id))) {
      add("frame.id", `${file}: the frame at frames[${f}] has no id of its own (\`world\` is the root and is never declared).`, file, `frames[${f}]`);
      continue;
    }
    frames.set(frame.frame_id, { frame, sound: true });
  }
  for (const [f, frame] of listed.entries()) {
    const at = `frames[${f}]`;
    const read = isObject(frame) ? frames.get(frame.frame_id) : null;
    if (!read || read.frame !== frame) continue;
    const name = frame.frame_id, stop = reachOf(name, frames, reach);
    if (stop !== null) {
      // Each stop's words written once and shared by every sentence that quotes it (B7 of the bounds round's search: a
      // stop of 3 MB met by 1,000 frames was written 1,000 times, and the reader ran out of memory); the words as they were.
      // Cut as a sentence is (cutSentence), so that the report of 1,000 such sentences can be written. A frame that names
      // no parent stops at undefined, quoted as before B7 (found by the delta round's maker: the reader threw). Its first
      // characters counted as the tools' validator slices its quote (firstOf, code points: note 1 of the lead's check of
      // af190ff14, 11 December 2026, where a stop of characters outside the basic plane was cut at half of them).
      if (!quoted.has(stop[0])) quoted.set(stop[0], firstOf(String(JSON.stringify(stop[0])), SENTENCE_LIMIT + 1));
      add("frame.parent", cutSentence(`${file}: the frame ${JSON.stringify(name)} does not reach \`world\` through declared parents (at ${quoted.get(stop[0])}).`), file, `${at}.parent_frame_id`);
      read.sound = false;
    }
    // Every frame states where it comes from (section 5.4).
    origin(add, frame.origin, file, `${at}.origin`);
    const drives = ["static", "pose_track_id", "phase_attachment"].filter((key) => own(frame, key));
    if (drives.length !== 1) {
      add("frame.transform", `${file}: the frame ${JSON.stringify(name)} has ${drives.length} of a static transform, a pose track and a phase attachment: it has exactly one.`, file, at);
      read.sound = false;
      continue;
    }
    if (drives[0] === "static") read.sound = rigid(add, frame.static, file, `${at}.static`, `the static transform of ${JSON.stringify(name)}`) && read.sound;
    else if (drives[0] === "phase_attachment") {
      const mount = isObject(frame.phase_attachment) ? frame.phase_attachment : {};
      const track = tracks.get(mount.track_id)?.track;
      if (!track || track.kind !== "phase" || !Array.isArray(track.entity_ids) || track.entity_ids.length !== 1) {
        add("frame.track", `${file}: the frame ${JSON.stringify(name)} is turned by ${JSON.stringify(mount.track_id)}, which is not a declared phase track of one entity.`, file, `${at}.phase_attachment.track_id`);
        read.sound = false;
      }
      const axis = unit(add, mount.axis_in_mount, 3, file, `${at}.phase_attachment.axis_in_mount`, `the axis of ${JSON.stringify(name)}`);
      const mounted = rigid(add, mount.mount, file, `${at}.phase_attachment.mount`, `the mount of ${JSON.stringify(name)}`);
      const rest = rigid(add, mount.rest, file, `${at}.phase_attachment.rest`, `the rest transform of ${JSON.stringify(name)}`);
      read.sound = read.sound && axis && mounted && rest;
    } else {
      // A frame a pose drives: a declared rigid pose that lists it, under the parent the pose is given in. A heading
      // (a direction track) is never a full pose.
      const found = tracks.get(frame.pose_track_id), track = found?.track, listed = poseFrames(track);
      let says = null, field = `${at}.pose_track_id`;
      if (!track || track.kind !== "rigid_pose") says = `is driven by ${JSON.stringify(frame.pose_track_id)}, which is ${track ? `a ${track.kind} track, not a rigid pose: a heading or a position is never a full pose` : "not a declared track"}`;
      // Rule 18's one exception (revision 2.0, step 5; answer 9): a population's pose drives no frame.
      else if (own(track, "population_id")) says = `is driven by ${JSON.stringify(frame.pose_track_id)}, a pose of a population, which drives no frame: a member that others stand on is followed, with a pose track of its own`;
      else if (listed && !listed.includes(name)) says = `is driven by the pose track ${JSON.stringify(track.track_id)}, whose frame_ids ${JSON.stringify(listed)} do not list it`;
      // A parent not given is null, as the tools' validator reads it (dict.get): one absent and one null are one parent.
      else if ((frame.parent_frame_id ?? null) !== (track.parent_frame_id ?? null)) [says, field] = [`has the parent ${JSON.stringify(frame.parent_frame_id ?? null)}, and the pose track ${JSON.stringify(track.track_id)} that drives it gives its poses in ${JSON.stringify(track.parent_frame_id ?? null)}: one parent`, `${at}.parent_frame_id`];
      if (says) add("frame.track", `${file}: the frame ${JSON.stringify(name)} ${says}.`, file, field);
      read.sound = read.sound && !says && Boolean(listed) && found.sound;
    }
  }
  // Each frame a pose track lists is a declared frame that the track drives: the two name each other.
  for (const [t, track] of (Array.isArray(view.tracks) ? view.tracks : []).entries()) {
    const listed = isObject(track) && track.kind === "rigid_pose" && tracks.get(track.track_id)?.track === track ? poseFrames(track) : null;
    for (const frameId of listed ?? []) {
      if (frames.get(frameId)?.frame.pose_track_id !== track.track_id) add("frame.track", `${file}: the pose track ${JSON.stringify(track.track_id)} lists the frame ${JSON.stringify(frameId)}, which is ${frames.has(frameId) ? "not driven by it" : "not declared"}.`, file, `tracks[${t}].frame_ids`);
    }
  }
  // A position or a direction is expressed in a declared frame, or in the world.
  for (const [t, track] of (Array.isArray(view.tracks) ? view.tracks : []).entries()) {
    if (isObject(track) && (track.kind === "position" || track.kind === "direction") && tracks.get(track.track_id)?.track === track && isId(track.frame_id) && track.frame_id !== "world" && !frames.has(track.frame_id)) add("track.field", `${file}: the ${track.kind} track ${JSON.stringify(track.track_id)} is expressed in the frame ${JSON.stringify(track.frame_id)}, which is not declared.`, file, `tracks[${t}].frame_id`);
    // A vector quantity's components are in a declared frame, or in the world.
    const quantity = isObject(track) && track.kind === "quantity" && tracks.get(track.track_id)?.track === track ? track.quantity : null;
    if (own(quantity, "components") && isId(quantity.basis_frame_id) && quantity.basis_frame_id !== "world" && !frames.has(quantity.basis_frame_id)) add("quantity.field", `${file}: the vector quantity of the track ${JSON.stringify(track.track_id)} is in the frame ${JSON.stringify(quantity.basis_frame_id)}, which is not declared.`, file, `tracks[${t}].quantity.basis_frame_id`);
  }

  // ---- entities, shapes and relationships
  // An id of a member's form for a population the view declares is no declared entity's (revision 2.0, step 5):
  // `entities` takes such an id where an entity's is taken (Known), and `lives` gives a member's lifetime once its
  // population is held (Lives).
  const entities = new Known([], populations), lives = new Lives();
  for (const [e, entity] of (Array.isArray(view.entities) ? view.entities : []).entries()) {
    const at = `entities[${e}]`;
    // An entity's id is at most NAMES.limits.id characters, of its looser words (D1 of the lead's review of the combined
    // head): past it the entity is refused once, its id not written, and enters neither the entities nor the lives.
    if (isObject(entity) && typeof entity.id === "string" && !withinIdLimit(entity.id)) {
      add("entity.id", `${file}: the entity at ${at} has an id ${codePoints(entity.id).toLocaleString("en-US")} characters long: an id has at most ${NAMES.limits.id}.`, file, at);
      continue;
    }
    if (!(isObject(entity) && isText(entity.id) && !entities.declared(entity.id))) {
      add("entity.id", `${file}: the entity at ${at} has no id of its own.`, file, at);
      continue;
    }
    if (populationOf(entity.id, populations) !== null) {
      add("entity.id", `${file}: the entity at ${at} has the id ${JSON.stringify(entity.id)}, of a member's form for the population ${JSON.stringify(populationOf(entity.id, populations))}: a member's id is derived from its population's table, and no declared entity has one.`, file, at);
      continue;
    }
    entities.set(entity.id, entity);
    const life = entity.lifetime;
    let ok = isText(entity.label) && isNamespaced(entity.type) && NAMES.instance_kinds.includes(entity.instance_kind);
    ok = ok && own(life, "birth_s") && own(life, "death_s") && ["birth_s", "death_s"].every((key) => life[key] === null || isNumber(life[key]));
    ok = ok && (life.birth_s === null || life.death_s === null || life.birth_s < life.death_s);
    ok = ok && (!own(entity, "frame_id") || (typeof entity.frame_id === "string" && (frames.has(entity.frame_id) || entity.frame_id === "world")));
    if (!ok) {
      add("entity.field", `${file}: the entity ${JSON.stringify(entity.id)} needs a label, a type written <namespace>.<word>, an instance kind, a lifetime of birth_s and death_s in order, and a declared frame where it names one.`, file, at);
      continue;
    }
    reserved(add, entity.type, NAMES.cells_entity_types, example, "entity type", file, `${at}.type`);
    const wrongTaxon = own(entity, "taxon") ? taxonWrong(entity.taxon) : null;
    if (wrongTaxon) add("entity.field", `${file}: the entity ${JSON.stringify(entity.id)} ${wrongTaxon}.`, file, `${at}.taxon`);
    lives.set(entity.id, life);
    // An entity born or retired within the run needs the reader of lifetimes (section 6.2).
    if ((life.birth_s !== null || life.death_s !== null) && !required.has(NAMES.lifetime_capability)) add("capability.undeclared", `${file}: the entity ${JSON.stringify(entity.id)} has the lifetime [${life.birth_s}, ${life.death_s}), which needs ${NAMES.lifetime_capability}, and the run does not require it.`, file, `${at}.lifetime`);
  }

  // ---- domains (sections 8.2, 8.3 and 8.5): each one's declaration and epochs (Domain.sound), and the capability its kind
  // needs, decided by its kind alone; then the static arrays and the kind's own rules of each sound one's epochs.
  const domains = new Map(), seenDomains = new Set(), scope = { add, index, file, used }; // `domains` is a required section, said with the others above
  for (const [d, data] of (Array.isArray(view.domains) ? view.domains : []).entries()) {
    const at = `domains[${d}]`;
    if (!(isObject(data) && isId(data.domain_id) && !seenDomains.has(data.domain_id))) {
      add("domain.field", `${file}: the domain at ${at} has no id of its own.`, file, at);
      continue;
    }
    seenDomains.add(data.domain_id);
    const Kind = typeof data.kind === "string" ? ownValue(DOMAINS, data.kind) ?? null : null;
    if (Kind && Kind.CAPABILITY !== null && !required.has(Kind.CAPABILITY)) add("capability.undeclared", `${file}: the domain ${JSON.stringify(data.domain_id)} is a ${Kind.KIND}, which needs ${Kind.CAPABILITY}, and the run does not require it.`, file, `${at}.kind`);
    // A population of junctions needs what a junction's relationships need (revision 2.0, step 5; the lane's choice).
    if (Kind === PopulationDomain && own(data, "joins") && !required.has(NAMES.relationship_capability[NAMES.junction_kinds[0]])) add("capability.undeclared", `${file}: the population ${JSON.stringify(data.domain_id)} joins another, a population of junctions, which needs ${NAMES.relationship_capability[NAMES.junction_kinds[0]]}, and the run does not require it.`, file, `${at}.joins`);
    if (!Kind || !Kind.sound(data, entities, frames, timed ? time : null)) {
      add("domain.field", `${file}: the domain ${JSON.stringify(data.domain_id)} needs a kind of ${Object.keys(DOMAINS).join(", ")}, ${Kind?.PLACED ?? Domain.PLACED}, and its topology epochs in time order inside the run with no gap and no overlap, each with an id of its own, start_s, end_s (null: the run's end, the last only) and ${Kind ? Kind.wants() : "what its kind asks"}.`, file, at);
      continue;
    }
    const domain = new Kind(data, at, scope);
    domains.set(domain.id, domain);
    if (Kind === PopulationDomain) reserved(add, data.of.type, NAMES.cells_entity_types, example, "type of a population's members", file, `${at}.of.type`);
    domain.checkEpochs(entities, lives, timed ? time.end_s : null);
  }
  // A large sheet (revision 2.0, step 5): a surface's faces against the population they are the members of, and junctions
  // against the population they join, once every domain is read (the tools' validator: check_domains).
  const declaredOnes = declaredPopulations(view);
  for (const domain of domains.values()) {
    if (domain instanceof SurfaceDomain) domain.checkFaces(domains, declaredOnes, timed ? time.end_s : null);
    else if (domain instanceof PopulationDomain) domain.checkJoins(domains, declaredOnes, entities);
  }
  // A seam's frame, once every surface's faces are held, whatever the order of the domains (the tools' validator: the same).
  for (const domain of domains.values()) if (domain instanceof PopulationDomain) domain.checkSeams(domains);

  // ---- the entries of the tracks that lie on a domain's elements (sections 8.2 to 8.5). A track that names its domain is
  // of the domain's one entity and kind, and each of its entries is held against the epoch it names (Domain.checkEntry). A
  // track that shares another track's elements (a curve's material frames, a quantity on its points) is of the same
  // entity, on the same stream, and in each segment names that track's epoch and lists its ids. Then each kind's own
  // rules over the tracks on it. A domain that is not sound is said once, of the domain; an entry that is not sound, once,
  // of its own track.
  const supports = new Map();
  for (const stream of Array.isArray(view.streams) ? view.streams : []) {
    for (const segment of isObject(stream) && Array.isArray(stream.segments) ? stream.segments : []) {
      const support = isObject(segment) ? segment.support : null;
      if (isId(stream.stream_id) && isObject(segment) && isId(segment.segment_id) && isObject(support) && isNumber(support.start_s) && isNumber(support.end_s) && typeof support.end_inclusive === "boolean") supports.set(`${stream.stream_id}\n${segment.segment_id}`, support);
    }
  }
  // The tracks that name their domain: each one's domain, of its entity and of the kind its elements are of.
  const lies = new Map(), held = new Map(), readable = new Map();
  for (const [name, { track, at }] of tracks) {
    const on = liesOn(track);
    if (on.by !== "domain_id" || !Array.isArray(track.entity_ids) || track.entity_ids.length !== 1 || !isId(track.domain_id)) continue; // said by the track's own check
    const domain = domains.get(track.domain_id);
    if (!domain) {
      if (!(Array.isArray(view.domains) && view.domains.some((item) => isObject(item) && item.domain_id === track.domain_id))) add("track.field", `${file}: the ${track.kind} track ${JSON.stringify(name)} lies in the domain ${JSON.stringify(track.domain_id)}, which is not declared.`, file, `${at}.domain_id`);
      continue;
    }
    if (domain.entity !== track.entity_ids[0]) {
      add("track.field", `${file}: the ${track.kind} track ${JSON.stringify(name)} is of ${JSON.stringify(track.entity_ids[0])}, and its domain ${JSON.stringify(domain.id)} of ${JSON.stringify(domain.entity)}.`, file, `${at}.domain_id`);
      continue;
    }
    if (ELEMENT_AXES[on.axis].kind !== domain.constructor) {
      add("track.field", `${file}: the ${track.kind} track ${JSON.stringify(name)} lies on ${elementsWords(on.axis)}, and its domain ${JSON.stringify(domain.id)} is a ${domain.constructor.KIND}.`, file, `${at}.domain_id`);
      continue;
    }
    lies.set(name, domain);
  }
  /** What the reader reads of an entry on a domain's elements: its epoch, the ids and the number of its elements, and its static arrays. */
  const readOf = (domain, track, found) => {
    const axis = elementAxis(track), spec = domain.constructor.ELEMENTS[axis];
    return { epoch: found.epoch, ids: found.ids[axis], count: domain.epochs.get(found.epoch)[spec.count], statics: found.statics };
  };
  for (const item of points) {
    const track = tracks.get(item.track).track, key = `${item.track}\n${item.segment}`;
    if (liesOn(track).by !== "domain_id") continue;
    held.set(key, null);
    const domain = lies.get(item.track);
    if (!domain || !item.complete || !domain.ready(track)) continue;
    const found = domain.checkEntry(track, item, supports.get(`${track.stream_id}\n${item.segment}`));
    if (!found) continue;
    held.set(key, found);
    readable.set(key, readOf(domain, track, found));
  }
  // The tracks that share another track's elements.
  const following = new Map();
  for (const [name, { track, at }] of tracks) {
    const on = liesOn(track);
    if (on.by === undefined || on.by === "domain_id" || !isId(ownValue(track, on.by))) continue;
    const other = tracks.get(track[on.by])?.track;
    if (!(other && other.kind === on.follows && JSON.stringify(other.entity_ids) === JSON.stringify(track.entity_ids) && other.stream_id === track.stream_id)) {
      add("track.field", `${file}: the ${track.kind} track ${JSON.stringify(name)} lies on the ${on.follows} track ${JSON.stringify(track[on.by])}, which is not a declared ${on.follows} track of the same entity on the same stream.`, file, `${at}.${on.by}`);
      continue;
    }
    following.set(name, track[on.by]);
  }
  for (const item of points) {
    const other = following.get(item.track);
    if (other === undefined || !item.complete) continue;
    const domain = lies.get(other), key = `${other}\n${item.segment}`, field = "topology_epoch";
    if (!domain) continue; // the other track's domain is said of it
    if (!held.has(key)) {
      add("track.epoch", `${file}: the track ${JSON.stringify(item.track)} gives values on the elements of ${JSON.stringify(other)} in ${JSON.stringify(item.segment)}, where that track has none.`, file, item.at);
      continue;
    }
    const reference = held.get(key);
    if (!reference) continue; // the other track's entry is not sound, which is said of it
    if (ownValue(item.entry, field) !== reference.epoch) {
      add("track.epoch", `${file}: the track ${JSON.stringify(item.track)} names the epoch ${JSON.stringify(ownValue(item.entry, field))} for ${JSON.stringify(item.segment)}, and the track ${JSON.stringify(other)} it lies on names ${JSON.stringify(reference.epoch)} there.`, file, `${item.at}.${field}`);
      continue;
    }
    const track = tracks.get(item.track).track;
    if (domain.sameIds(track, item, reference.ids, `those of ${JSON.stringify(other)}`)) readable.set(`${item.track}\n${item.segment}`, readOf(domain, track, { ...reference, statics: {} }));
  }
  for (const domain of domains.values()) domain.checkTracks(tracks);
  // The entries of the tracks of a population (revision 2.0, step 5): each held against the epoch it names. Their rows,
  // against the epoch's table, are held when they are read (package.js, RunView.verify).
  for (const item of members) {
    const track = tracks.get(item.track).track, domain = domains.get(track.population_id);
    if (!(domain instanceof PopulationDomain) || !item.complete) continue;
    const epoch = domain.checkEntry(track, item, supports.get(`${track.stream_id}\n${item.segment}`));
    if (epoch) readable.set(`${item.track}\n${item.segment}`, { epoch: epoch.epoch_id, count: epoch.member_count, population: domain.id });
  }
  // What the reader reads of a track on a domain's elements, or of a population: an entry is read only where its epoch and
  // its elements are sound.
  for (const [name, read] of tracks) {
    if (!own(TRACKS, read.track.kind) || (elementAxis(read.track) === "entity" && !read.population)) continue;
    for (const [segment, entry] of read.entries) {
      const found = readable.get(`${name}\n${segment}`);
      read.entries.set(segment, entry && found ? Object.assign(entry, found) : null);
    }
  }
  // ---- fields, given by a rule or on a grid (revision 2.0, steps 3 and 6: docs/spatial_replay_v2/FIELDS.md), each field
  // track's entries against its grid, and each quantity sampled from a field.
  const { declared: declaredFields, sound: fields } = checkFields(add, view, entities, frames, file, timed ? time : null, required);
  const grided = checkOnFields({ add, index, used, file, ranged }, view, tracks, grids, declaredFields, fields, entities, supports);
  const exchanged = checkOnExchanges({ add, index, file }, view, tracks, exchanges, declaredFields, fields, domains, supports);

  // ---- each chunk's least and most (revision 2.0, step 4), on every array a place of the view names: every place has
  // named its arrays by now (the streams, the tracks, the domains' epochs, the curves' entries and the fields' levels).
  checkRanges(add, index, used, ranged);
  checkSampled(add, view, tracks, declaredFields, file);

  // A shape's track: a declared track of the kind it needs that records the shape's entity, in the shape's frame. A
  // track expressed in a frame that is not declared is said once, of the track (track.field), and not again here.
  const drawnBy = (shape, key, kind) => {
    const track = tracks.get(shape[key])?.track;
    if (!(track && track.kind === kind && Array.isArray(track.entity_ids) && track.entity_ids.includes(shape.entity_id))) return false;
    return track.frame_id === shape.frame_id || !(track.frame_id === "world" || frames.has(track.frame_id));
  };
  // The shapes, in this order, so that one fault gives one code: the capabilities each needs (capability.undeclared); its
  // id, entity, frame and kind, each dimension by its rule, what it stands at or follows, and see_through
  // (representation.field, and nothing more of it is read); the norm of each of its unit vectors (rule 7, unit.norm);
  // where they are units, its kind's rule across its dimensions (representation.field); its origin.
  const shapes = new Map(), seenShapes = new Set();
  for (const [r, shape] of (Array.isArray(view.representations) ? view.representations : []).entries()) {
    const at = `representations[${r}]`;
    for (const name of shapeNeeds(shape)) if (!required.has(name)) add("capability.undeclared", `${file}: the shape at ${at} needs ${name}, which the run does not require.`, file, at);
    if (own(shape, "population_id")) {
      // A shape of a population (revision 2.0, step 5): drawn once for each member alive, placed by its track.
      if (checkPopulationShape(add, shape, at, tracks, frames, populations, seenShapes, file)) shapes.set(shape.representation_id, shape);
      continue;
    }
    let ok = isObject(shape) && isId(shape.representation_id) && !seenShapes.has(shape.representation_id);
    ok = ok && entities.has(shape.entity_id) && (frames.has(shape.frame_id) || shape.frame_id === "world") && typeof shape.kind === "string" && own(SHAPES, shape.kind);
    if (ok) {
      seenShapes.add(shape.representation_id); // its id is taken, whatever its dimensions
      ok = SHAPES[shape.kind].fields.every((key) => RULES[DIMENSIONS[key]](ownValue(shape, key)));
    }
    // A marker or a heading glyph stands at a static position or follows a position track: one of the two.
    if (ok && (shape.kind === "marker" || shape.kind === "heading_glyph")) {
      ok = own(shape, "position") !== own(shape, "position_track_id");
      ok = ok && (own(shape, "position") ? Array.isArray(shape.position) && shape.position.length === 3 && shape.position.every(isNumber) : drawnBy(shape, "position_track_id", "position"));
    }
    // Any other shape may say where it stands in its frame, in place of the frame's origin: three numbers. A segment says
    // where it is by its two ends, and has no position.
    if (ok && shape.kind !== "marker" && shape.kind !== "heading_glyph" && own(shape, "position")) ok = SHAPES[shape.kind].placed && Array.isArray(shape.position) && shape.position.length === 3 && shape.position.every(isNumber);
    if (ok && shape.kind === "heading_glyph") ok = drawnBy(shape, "direction_track_id", "direction");
    // A polyline or a tube follows the curve track of its entity, whose domain is in the shape's frame. A domain that is
    // not sound or not declared is said once, of the domain or the curve.
    if (ok && (shape.kind === "polyline" || shape.kind === "tube")) {
      const track = typeof shape.curve_track_id === "string" ? tracks.get(shape.curve_track_id)?.track : null;
      ok = Boolean(track) && track.kind === "curve" && JSON.stringify(track.entity_ids) === JSON.stringify([shape.entity_id]);
      const domain = ok && typeof track.domain_id === "string" ? domains.get(track.domain_id) : null;
      ok = ok && (!domain || domain.frame === shape.frame_id);
    }
    // A shape that draws a domain names a declared domain of its kind, of its entity, in its frame. A domain that is not
    // sound is said once, of the domain.
    if (ok && own(SHAPE_DOMAINS, shape.kind)) {
      const key = shape.domain_id, domain = typeof key === "string" ? domains.get(key) : null;
      if (typeof key !== "string") ok = false;
      else if (!domain) ok = Array.isArray(view.domains) && view.domains.some((item) => isObject(item) && item.domain_id === key);
      else ok = domain.constructor.KIND === SHAPE_DOMAINS[shape.kind] && domain.entity === shape.entity_id && domain.frame === shape.frame_id;
    }
    // Whether what lies inside a shape is shown: true or false, on a shape that has an inside. The drawing only.
    if (ok && own(shape, "see_through")) ok = SHAPES[shape.kind].inside && typeof shape.see_through === "boolean";
    if (!ok) {
      const dimensions = Object.entries(DIMENSIONS).map(([key, rule]) => `${key}: ${RULE_WORDS[rule]}`).join("; "), inside = Object.keys(SHAPES).filter((kind) => SHAPES[kind].inside).join(", "), unplaced = Object.keys(SHAPES).filter((kind) => !SHAPES[kind].placed).join(", ");
      add("representation.field", `${file}: the shape at ${at} needs an id of its own, a declared entity and frame, a kind of ${Object.keys(SHAPES).join(", ")} and that kind's dimensions (${dimensions}); a marker or a heading glyph a static position or a position track, not both; a heading glyph its direction track; a polyline or a tube the curve track of its entity; a surface the domain of its entity, of the kind surface, in its frame; see_through, where it is given, true or false on a shape with an inside (${inside}); a position, where it is given, three numbers on a shape that may have one (not ${unplaced}); and each track it follows must record its entity in its frame.`, file, at);
      continue;
    }
    shapes.set(shape.representation_id, shape);
    const spec = SHAPES[shape.kind], name = shape.representation_id;
    // Every unit vector of the shape is held (each said), and its rule across its dimensions only where all are units.
    const units = spec.fields.filter((key) => DIMENSIONS[key] === "unit").map((key) => unit(add, shape[key], 3, file, `${at}.${key}`, `the ${key} of the shape ${JSON.stringify(name)}`));
    if (units.every(Boolean) && spec.across !== null && !ACROSS[spec.across].holds(shape)) add("representation.field", `${file}: the ${shape.kind} ${JSON.stringify(name)} at ${at} needs ${ACROSS[spec.across].words}.`, file, at);
    origin(add, shape.origin, file, `${at}.origin`);
  }

  // ---- body models (revision 2.0, step 8): each bound to a kind of the registry
  checkBodyModels(add, view, entities, frames, tracks, file, required);

  // ---- relationships (section 6): each one's kind in words, its two declared entities and its intervals
  // (relationship.field); the capability their kinds need (capability.undeclared, once); and each junction's two
  // relationships (junction.ends).
  const relations = Array.isArray(view.relationships) ? view.relationships : [], sound = [];
  for (const [r, relation] of relations.entries()) {
    const spans = isObject(relation) ? relation.intervals : null;
    let ok = isObject(relation) && isText(relation.kind) && entities.has(relation.from) && entities.has(relation.to);
    ok = ok && Array.isArray(spans) && spans.every((span) => isObject(span) && isNumber(span.start_s) && (span.end_s == null || (isNumber(span.end_s) && span.start_s < span.end_s)));
    sound.push(ok);
    if (!ok) add("relationship.field", `${file}: the relationship at relationships[${r}] needs a kind, two declared entities and its intervals of start_s and end_s.`, file, `relationships[${r}]`);
  }
  for (const need of relationshipNeeds(relations)) if (!required.has(need)) add("capability.undeclared", `${file}: the view has a relationship of a kind that needs ${need} (${Object.keys(NAMES.relationship_capability).filter((kind) => NAMES.relationship_capability[kind] === need).join(" or ")}), which the run does not require.`, file, "relationships");
  const junctions = checkJunctions(add, relations, sound, file), named = new Set(relations.filter((relation) => isObject(relation) && NAMES.junction_kinds.includes(relation.kind) && typeof relation.from === "string").map((relation) => relation.from));
  // A quantity that says how it is signed (directed) is of junctions: each declared entity of its track is one by its
  // declaration (`named`). A word other than the contract's is said with the quantity, an undeclared entity with the track.
  // A large sheet's junctions (revision 2.0, step 5) are the members of a population that joins another, by its
  // declaration, sound or not: a track of such a population may say it, and so may a track of such members by their ids;
  // a track of a population that joins none may not. The tools' validator holds the same (check_directed).
  const joining = new Set(listOf(view, "domains").filter((item) => isObject(item) && item.kind === "population" && isId(item.domain_id) && own(item, "joins")).map((item) => item.domain_id));
  const ofPopulations = declaredPopulations(view);
  for (const [t, track] of (Array.isArray(view.tracks) ? view.tracks : []).entries()) {
    if (!(isObject(track) && tracks.get(track.track_id)?.track === track && own(quantityOf(track), "directed"))) continue;
    const population = own(track, "entity_ids") ? null : track.population_id;
    if (typeof population === "string" && ofPopulations.has(population) && !joining.has(population)) {
      add("quantity.field", `${file}: the quantity of the track ${JSON.stringify(track.track_id)} says how it is signed (directed), and its population ${JSON.stringify(population)} is of no junctions (a population that says joins).`, file, `tracks[${t}].quantity.directed`);
      continue;
    }
    if (!Array.isArray(track.entity_ids)) continue;
    const stray = track.entity_ids.find((id) => typeof id === "string" && entities.has(id) && !named.has(id) && populationOf(id, joining) === null);
    if (stray !== undefined) add("quantity.field", `${file}: the quantity of the track ${JSON.stringify(track.track_id)} says how it is signed (directed), and its entity ${JSON.stringify(stray)} is no junction (an entity with a relationship of the kind ${NAMES.junction_kinds[0]} and one of the kind ${NAMES.junction_kinds[1]}).`, file, `tracks[${t}].quantity.directed`);
  }
  // ---- each summary recorded over a population (revision 2.0, step 5; summaryProblem), said once for its track; and a bin's
  // low and high on the members of a quantity that is no distribution, which would be passed over in silence (the lane's
  // choice). The tools' validator holds the same (check_summaries).
  for (const [t, track] of (Array.isArray(view.tracks) ? view.tracks : []).entries()) {
    const mine = isObject(track) && tracks.get(track.track_id)?.track === track, quantity = mine ? quantityOf(track) : {};
    let found = own(quantity, "summary") ? summaryProblem(track, view, tracks, frames) : null;
    const members = Array.isArray(quantity.members) ? quantity.members : [];
    if (!own(quantity, "summary") && members.some((member) => isObject(member) && NAMES.bin_keys.some((key) => own(member, key)))) found = ["quantity.summary", "gives a member a bin's low or high, and is no distribution"];
    if (found) add(found[0], `${file}: the quantity of the track ${JSON.stringify(track.track_id)} ${found[1]}.`, file, `tracks[${t}].quantity`);
  }
  // ---- a member's id where an entity's is taken (revision 2.0, step 5): written the one way, said here; standing in its
  // population's tables, held when they are read (package.js, RunView.verify).
  for (const [field, words] of memberIdsWrong(entityPlaces(view), populations)) add("entity.id", `${file}: ${field} ${words}.`, file, field);
  return { streams, tracks, frames, entities, lives, shapes, domains, fields, grids: grided, exchanges: exchanged, junctions, populations, start: timed ? time.start_s : null, end: timed ? time.end_s : null, example };
}

/** The capabilities a view's relationships need of its reader, decided by their kinds alone, wherever one is given (the
 *  name table's relationship_capability: a reader of revision 1.6 holds a relationship's kind to no list). Sorted. */
function relationshipNeeds(relations) {
  const needs = new Set();
  for (const relation of relations) if (isObject(relation) && typeof relation.kind === "string" && own(NAMES.relationship_capability, relation.kind)) needs.add(NAMES.relationship_capability[relation.kind]);
  return [...needs].sort();
}

/** Whether two relationships hold over the same intervals: as many, in the same order, each with the same start_s and the
 *  same end_s as 64-bit numbers, a null or absent end (the run's end) the same as another. */
function sameIntervals(first, second) {
  if (first.length !== second.length) return false;
  return first.every((a, k) => {
    const b = second[k], x = ownValue(a, "end_s") ?? null, y = ownValue(b, "end_s") ?? null;
    return sameTime(a.start_s, b.start_s) && (x === null) === (y === null) && (x === null || sameTime(x, y));
  });
}

/**
 * Each junction's two relationships (junctions@1): an entity that is the `from` of a relationship of a junction's kinds
 * has exactly one of each, over the same intervals, to two different entities, neither of them itself (junction.ends,
 * once for each junction). A junction one of whose relationships is not sound (`sound`, by its place) is said as
 * relationship.field, and not held on. Returns the junctions whose ends are as stated: Map(id -> { id, from, to,
 * intervals }), its first end, its second, and when it holds, frozen; the tools' validator holds the same
 * (check_relationships).
 */
function checkJunctions(add, relations, sound, file) {
  const ends = new Map(), junctions = new Map(), [firstKind, secondKind] = NAMES.junction_kinds;
  for (const [r, relation] of relations.entries()) {
    if (!(isObject(relation) && NAMES.junction_kinds.includes(relation.kind) && typeof relation.from === "string")) continue;
    if (!ends.has(relation.from)) ends.set(relation.from, []);
    ends.get(relation.from).push({ r, relation, sound: sound[r] });
  }
  for (const [junction, held] of ends) {
    if (!held.every((item) => item.sound)) continue; // a relationship of it that is not sound is said as relationship.field
    const first = held.filter((item) => item.relation.kind === firstKind).map((item) => item.relation), second = held.filter((item) => item.relation.kind === secondKind).map((item) => item.relation);
    let wrong;
    if (first.length !== 1 || second.length !== 1) wrong = `has ${first.length} relationships of the kind ${firstKind} and ${second.length} of the kind ${secondKind}: exactly one of each`;
    else if (first[0].to === second[0].to) wrong = `has both its ends at ${JSON.stringify(first[0].to)}: a junction joins two different entities`;
    else if (first[0].to === junction || second[0].to === junction) wrong = "has itself as one of its ends: a junction joins two other entities";
    else if (!sameIntervals(first[0].intervals, second[0].intervals)) wrong = `holds its first end over ${JSON.stringify(first[0].intervals)} and its second over ${JSON.stringify(second[0].intervals)}: its two relationships hold over the same intervals`;
    else {
      const intervals = Object.freeze(first[0].intervals.map((span) => Object.freeze({ start_s: span.start_s, end_s: ownValue(span, "end_s") ?? null })));
      junctions.set(junction, Object.freeze({ id: junction, from: first[0].to, to: second[0].to, intervals }));
      continue;
    }
    add("junction.ends", `${file}: the junction ${JSON.stringify(junction)} ${wrong}.`, file, `relationships[${held[0].r}]`);
  }
  return junctions;
}

/**
 * A run's events, against what `checkView` read. Returns the events that are sound. A track an exact event breaks
 * must be broken at the event's time, as the same 64-bit number: by a segment of its stream that starts there, or by
 * a held sample there. Whether a held sample is there takes the track's times, which `heldAt(track, time)` answers
 * (true or false); where it is not given, an event with no segment start at its time is left to the whole check
 * (RunView.verify), and only that check says `event.boundary`.
 */
/**
 * The starts of a stream's segments, read once for every event that breaks a track on it (F10 of the search, 10 December
 * 2026): whether a time is one of them, as sameTime holds it, and the nearest, the first in their order at the least
 * distance, as a reduce over them all gave it: grouped by value and sorted, the search widened from the two neighbours
 * while the distance stays the least (the tools' validator's Starts).
 */
function startsOf(values) {
  const firstOf = new Map(); // a value -> its group's first [k, value] in their order (+0 and -0 one key, one distance)
  values.forEach((value, k) => {
    if (isNumber(value) && !firstOf.has(value)) firstOf.set(value, [k, value]);
  });
  const keys = [...firstOf.keys()].sort((a, b) => a - b), firsts = keys.map((key) => firstOf.get(key));
  const distance = (j, time) => Math.abs(firsts[j][1] - time);
  // The first of a run of groups (B5 of the bounds round's search: a time far from many tiny starts is at one rounded
  // distance from them all, and each break walked every group): least[j][i], the place of the first in their order of
  // the groups i to i + 2**j - 1, made once, the first time a run of more than two groups is asked of.
  const least = [];
  const firstIn = (low, high) => {
    const earlier = (a, b) => (firsts[b][0] < firsts[a][0] ? b : a);
    if (high - low < 2) return firsts.slice(low, high + 1).reduce((a, b) => (b[0] < a[0] ? b : a));
    if (!least.length) {
      least.push(firsts.map((_, j) => j));
      while (2 ** least.length <= firsts.length) {
        const last = least[least.length - 1], step = 2 ** (least.length - 1);
        least.push(last.slice(0, last.length - step).map((a, i) => earlier(a, last[i + step])));
      }
    }
    const span = Math.floor(Math.log2(high - low + 1));
    return firsts[earlier(least[span][low], least[span][high - 2 ** span + 1])];
  };
  // The first place in [low, high) where `ask` holds, of a run where it holds from some place on.
  const firstWhere = (low, high, ask) => {
    while (low < high) {
      const middle = (low + high) >> 1;
      if (ask(middle)) high = middle;
      else low = middle + 1;
    }
    return low;
  };
  return {
    has: (time) => isNumber(time) && firstOf.has(time),
    nearest(time) {
      if (!keys.length) return null;
      const at = firstWhere(0, keys.length, (j) => !(keys[j] < time));
      const best = Math.min(...[at - 1, at].filter((j) => j >= 0 && j < keys.length).map((j) => distance(j, time)));
      // The groups at the least distance lie in one run on each side (distances grow, as rounded, away from the time).
      let low = at, high = at - 1;
      if (at > 0 && distance(at - 1, time) === best) low = firstWhere(0, at, (j) => distance(j, time) === best);
      if (at < keys.length && distance(at, time) === best) high = firstWhere(at, keys.length, (j) => distance(j, time) !== best) - 1;
      return firstIn(low, high)[1];
    },
  };
}

export function checkEvents(add, events, file, view, read, heldAt = null) {
  const sound = [], ids = new Set(), taken = new Set(), startsBy = new Map();
  const supports = new Map(); // stream id -> the supports of its segments (the first stream of an id)
  for (const stream of Array.isArray(view.streams) ? view.streams : []) {
    if (isObject(stream) && isId(stream.stream_id) && Array.isArray(stream.segments) && !supports.has(stream.stream_id)) supports.set(stream.stream_id, stream.segments.filter((segment) => isObject(segment) && isObject(segment.support)).map((segment) => segment.support));
  }
  const inside = (value) => isNumber(value) && (read.start === null || (read.start <= value && value <= read.end));
  for (const [e, event] of events.entries()) {
    // An absent list is none; one that is there is a list (null is not one).
    const at = `events[${e}]`, breaks = isObject(event) ? (own(event, "continuity") ? event.continuity : []) : null, named = isObject(event) ? (own(event, "entity_ids") ? event.entity_ids : []) : null;
    let ok = isObject(event) && isId(event.event_id) && !ids.has(event.event_id) && isNamespaced(event.kind) && (!own(event, "label") || isText(event.label));
    ok = ok && Array.isArray(named) && named.every((id) => read.entities.has(id));
    ok = ok && Array.isArray(breaks) && breaks.every((item) => isObject(item) && read.tracks.has(item.track_id) && typeof item.continuous === "boolean");
    if (!ok) {
      if (heldAt === null) add("event.field", `${file}: the event at ${at} needs an id of its own, a kind written <namespace>.<word>, and declared entities and tracks where it names them.`, file, at);
      continue;
    }
    ids.add(event.event_id);
    if (heldAt === null) reserved(add, event.kind, NAMES.cells_event_kinds, read.example, "event kind", file, `${at}.kind`);
    if (heldAt === null) origin(add, event.origin, file, `${at}.origin`);
    const timing = isObject(event.timing) ? event.timing : {};
    let timed;
    if (timing.kind === "exact") {
      timed = inside(timing.time_s) && isCount(timing.sequence) && !taken.has(`${timing.time_s}\n${timing.sequence}`);
      if (timed) taken.add(`${timing.time_s}\n${timing.sequence}`);
    } else timed = timing.kind === "interval" && inside(timing.earliest_s) && inside(timing.latest_s) && timing.earliest_s <= timing.latest_s;
    if (!timed) {
      if (heldAt === null) add("event.timing", `${file}: the event ${JSON.stringify(event.event_id)} needs an exact time inside the run with a sequence of its own at that time, or an interval in order inside the run.`, file, `${at}.timing`);
      continue;
    }
    sound.push(event);
    for (const [b, item] of breaks.entries()) {
      if (item.continuous) continue;
      const here = `${at}.continuity[${b}]`;
      if (timing.kind === "interval") {
        if (heldAt === null) add("event.interval", `${file}: the event ${JSON.stringify(event.event_id)} is known only within an interval, and is said to break the track ${JSON.stringify(item.track_id)}: it cannot drive a switch.`, file, here);
        continue;
      }
      const track = read.tracks.get(item.track_id).track;
      if (!startsBy.has(track.stream_id)) startsBy.set(track.stream_id, startsOf((supports.get(track.stream_id) ?? []).map((support) => support.start_s)));
      const starts = startsBy.get(track.stream_id);
      if (heldAt === null || starts.has(timing.time_s) || heldAt(track, timing.time_s)) continue;
      const nearest = starts.nearest(timing.time_s);
      add("event.boundary", `${file}: the event ${JSON.stringify(event.event_id)} breaks the track ${JSON.stringify(item.track_id)} at ${timing.time_s}, and its stream has no segment that starts there (the nearest starts at ${nearest}) and no held sample there: one boundary is one number.`, file, here);
    }
  }
  return sound;
}
