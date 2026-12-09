// A field given by a rule (revision 2.0, step 3: docs/spatial_replay_v2/FIELDS.md): the value at a place and a time, and
// how it was got. The reader's one evaluation of a rule; the engine's is field_value in
// src/cells/records/spatial_replay_contract.py, and the two give the same 64 bits for the same rule at the same place
// (tests/spatial_replay.test.mjs compares them as bits).
//
// Each form is worked out as the name table states it (NAMES.rule_forms): scalar 64-bit numbers, one operation at a time,
// strictly from the left as the brackets show, each difference, product and sum rounded on its own, no product and sum
// fused into one operation (JavaScript's arithmetic never fuses them). The step's sum is compared with `>= 0.0`, so a sum
// of -0.0 gives `above`. A box is closed: a place on a face is in it. Nothing here draws, fetches or reads an array: a
// rule is JSON alone.

import { NAMES, isNumber, own } from "./contract.js";

/** A rule's number as a 64-bit number; a TypeError where it is not a finite number (true and false are none). */
function ruleNumber(value, what) {
  if (!isNumber(value)) throw new TypeError(`${what} is not a finite number`);
  return value;
}

/** Three numbers of a rule or a place; a TypeError where they are not three finite numbers. */
function ruleTriple(value, what) {
  if (!(Array.isArray(value) && value.length === 3)) throw new TypeError(`${what} is not three numbers`);
  return value.map((item, k) => ruleNumber(item, `${what}[${k}]`));
}

/**
 * The value a rule gives at a place of its field's frame (three 64-bit numbers), or null outside its region. Its form's
 * arithmetic is the name table's, exactly (the module's head). A TypeError where the rule is not of the table's form.
 */
export function ruleValue(rule, place) {
  if (!(rule !== null && typeof rule === "object" && !Array.isArray(rule))) throw new TypeError("the rule is not an object");
  const form = rule.form;
  if (!(typeof form === "string" && own(NAMES.rule_forms, form))) throw new TypeError(`the rule's form is ${JSON.stringify(form)}, not one of ${Object.keys(NAMES.rule_forms).join(", ")}`);
  const [px, py, pz] = place;
  const region = rule.region, kind = region !== null && typeof region === "object" && !Array.isArray(region) ? region.kind : null;
  if (kind === "box") {
    const [lx, ly, lz] = ruleTriple(region.low, "the box's low"), [hx, hy, hz] = ruleTriple(region.high, "the box's high");
    if (!(lx <= px && px <= hx && ly <= py && py <= hy && lz <= pz && pz <= hz)) return null;
  } else if (kind !== "everywhere") throw new TypeError(`the rule's region is of the kind ${JSON.stringify(kind)}, not everywhere or box`);
  if (form === "uniform") return ruleNumber(rule.value, "the value");
  if (form === "gradient") {
    const value = ruleNumber(rule.value, "the value");
    const [ax, ay, az] = ruleTriple(rule.at, "at"), [gx, gy, gz] = ruleTriple(rule.gradient, "the gradient");
    return ((value + gx * (px - ax)) + gy * (py - ay)) + gz * (pz - az);
  }
  if (form === "step") {
    const below = ruleNumber(rule.below, "below"), above = ruleNumber(rule.above, "above");
    const [ax, ay, az] = ruleTriple(rule.at, "at"), [nx, ny, nz] = ruleTriple(rule.normal, "the normal");
    const total = (nx * (px - ax) + ny * (py - ay)) + nz * (pz - az);
    return total >= 0.0 ? above : below;
  }
  throw new Error(`the name table has the form ${JSON.stringify(form)}, and this evaluator has no branch for it`);
}

/**
 * The epoch of a list that holds a time, compared as 64-bit numbers: on the side `at`, the first whose [start_s, end_s)
 * holds it; on the side `before`, the first whose (start_s, end_s] holds it, the limit from the left. A null end_s is open
 * here: it is the run's end, which the caller holds. Null where no epoch holds the time.
 */
export function epochAt(epochs, time, side = "at") {
  for (const epoch of epochs) {
    const start = epoch.start_s, end = epoch.end_s === null ? Infinity : epoch.end_s;
    if (side === "before" ? start < time && time <= end : start <= time && time < end) return epoch;
  }
  return null;
}

export const OUTSIDE_EPOCHS = "No epoch of the field holds this time.";
export const OUTSIDE_REGION = "The place is outside the region of the epoch's rule: the field has none there.";
export const ON_A_GRID = "The field is given on a grid in this epoch, which this reader does not read yet.";

/**
 * The value of a field given by a rule at a place of its frame and a time, and how it was got:
 *   { status: "stated", value, epoch_id, form, origin }
 *   { status: "unavailable", why, reason, epoch_id? }   why: "outside_epochs", "outside_region" or "grid"
 * `place` is three finite numbers in the field's frame, `time` a finite number, `side` "at" or "before" (the limit from
 * the left). A null end of the last epoch is the run's end: a time past the run is the caller's to refuse. A TypeError
 * where the field, the place, the time or the side is not of the contract's form.
 */
export function valueAt(field, place, time, side = "at") {
  if (side !== "at" && side !== "before") throw new TypeError(`the side is ${JSON.stringify(side)}, not at or before`);
  const at = ruleTriple(place, "the place"), when = ruleNumber(time, "the time");
  const epochs = field?.epochs;
  const good = Array.isArray(epochs) && epochs.every((epoch) => epoch !== null && typeof epoch === "object" && !Array.isArray(epoch) && isNumber(epoch.start_s) && (epoch.end_s === null || isNumber(epoch.end_s)));
  if (!good) throw new TypeError("the field gives no epochs, each with its start_s and its end_s");
  const epoch = epochAt(epochs, when, side);
  if (!epoch) return { status: "unavailable", why: "outside_epochs", reason: OUTSIDE_EPOCHS };
  const id = epoch.epoch_id;
  if (own(epoch, "rule") === own(epoch, "grid")) throw new TypeError(`the epoch ${JSON.stringify(id)} gives both or neither of rule and grid`);
  if (own(epoch, "grid")) return { status: "unavailable", why: "grid", epoch_id: id, reason: ON_A_GRID };
  const rule = epoch.rule, value = ruleValue(rule, at);
  if (value === null) return { status: "unavailable", why: "outside_region", epoch_id: id, reason: OUTSIDE_REGION };
  return { status: "stated", value, epoch_id: id, form: rule.form, origin: rule.origin };
}

// ---- a field given on a grid (revision 2.0, step 6: FIELDS.md, "An epoch given on a grid")
//
// The engine's evaluation is grid_spots and grid_value in src/cells/records/spatial_replay_contract.py, and the two give
// the same 64 bits for the same values at the same place (tests/spatial_replay.test.mjs compares them as bits).

export const OUTSIDE_GRID = "The place is outside the grid: the field has no value there.";
export const BETWEEN_NODES = "The field is given at the grid's nodes only, and the place is not one.";
export const NOT_PRESENT = "The place is where the medium is not (the grid's present mask is 0 there).";
export const MASKED_CELL = "The value there is missing from the run at this time (its mask is 0).";

/** a + u * (b - a): the one blend of two 64-bit numbers, in time and in space, one operation at a time (the engine's lerp). */
export const lerp = (a, b, u) => a + u * (b - a);

/**
 * Where a place of the field's frame lies on a grid: along each axis (x, y, z) the place's fraction of the spacing from
 * the low corner, t = (p - low) / spacing, one subtraction and one division in 64 bits; then, for cells, the one cell that
 * holds the place (min(floor(t), n - 1): the grid is closed at its high face); for nodes, the node it is where t is whole
 * (so that a node's own value is its saved one), else, where `between` is linear, the two about it and the fraction past
 * the lower. Returns { axes }: for x, y and z, the one or two places along that axis, each [index, fraction] (the fraction
 * past the lower of two, else null); or { why }: "outside_grid" or "between_nodes".
 */
export function gridSpots(grid, place) {
  const node = grid.values_at === "node", linear = grid.between === "linear", axes = [];
  for (let a = 0; a < 3; a += 1) {
    const n = grid.shape[a], t = (place[a] - grid.low[a]) / grid.spacing[a], top = node ? n - 1 : n;
    if (!(0 <= t && t <= top)) return { why: "outside_grid" };
    if (!node) {
      axes.push([[Math.min(Math.floor(t), n - 1), null]]);
      continue;
    }
    const whole = Math.floor(t);
    if (t === whole) axes.push([[whole, null]]);
    else if (!linear) return { why: "between_nodes" };
    else axes.push([[whole, t - whole], [whole + 1, null]]);
  }
  return { axes };
}

/**
 * The value a grid gives at a place from one saved time's values. `at(z, y, x)` gives one cell's or node's { value,
 * present, valid } (present and valid 1 or 0), or null where its values are not read yet. A cell's value is its own;
 * between nodes the blend is linear along x, then y, then z, each lerp(a, b, f) with f the place's fraction past the lower
 * node, and only along the axes where the place lies between two. Returns { value, cells } (cells: each [z, y, x] read,
 * in the order the blend takes them), or { why }: "outside_grid", "between_nodes", "loading", "not_present" (a cell or node
 * it needs is where the medium is not) or "masked" (one it needs is missing at this time). The engine's grid_value gives
 * the same.
 */
export function gridValue(grid, place, at) {
  const spots = gridSpots(grid, place);
  if (spots.why) return { why: spots.why };
  const [xs, ys, zs] = spots.axes, cells = [], got = [];
  for (const [z] of zs) for (const [y] of ys) for (const [x] of xs) cells.push([z, y, x]);
  for (const [z, y, x] of cells) {
    const one = at(z, y, x);
    if (!one) return { why: "loading" };
    got.push(one);
  }
  if (got.some((one) => !one.present)) return { why: "not_present" };
  if (got.some((one) => !one.valid)) return { why: "masked" };
  let n = 0;
  const across = (spots, next) => {
    const ends = spots.map(() => next());
    return ends.length === 1 ? ends[0] : lerp(ends[0], ends[1], spots[0][1]);
  };
  const value = across(zs, () => across(ys, () => across(xs, () => got[n++].value)));
  return { value, cells };
}

/** The id of the field a quantity is sampled from (its `sampled_from`, FIELDS.md "The field as a body met it"), or null. */
export const sampledFrom = (track) => track?.declared?.quantity?.sampled_from?.field_id ?? null;

/**
 * A quantity's name, with its field's where it is sampled from a field the run states: "The level each body met, sampled
 * from The level of the medium". The view names it so wherever it charts it, with the field it was met in.
 */
export function sampledName(run, track) {
  const field = run?.fields?.get(sampledFrom(track));
  return field ? `${track.label}, sampled from ${field.label}` : track.label;
}
