// Play packages the view's drawing of bodies by their models is checked on (tests/spatial_body_models.test.mjs,
// tools/lib/spatial_bodies_rows.mjs), each made here from a fixture as the fixture tool writes it (tools/
// make_replay_fixtures.py, before packing) by rewriting its runs' views, and then packed by the packager
// (tools/pack_replay.py), whose validators each must pass. Their numbers are invented, as the fixtures' are, and they
// say so: each keeps its fixture's `example`.
//
//   rod-contrary       moving-rod, its body's entry saying what the convention would not guess: its shape is a second
//                      capsule, the rod's envelope (radius 530 nm), standing for the outer surface; its first four
//                      parts only are bound, each leaving along -axis; a categorical track of the parts (part-mode,
//                      "calm" and "busy") stands before the state its entry names (part-state)
//   rod-placed         moving-rod, part 2's mount 100 nm off the rod's surface, its entry saying the model places its
//                      foot (foot: "placed") on a frame that is no illustration: the entry fits, the convention refuses
//   rod-off-foot       the same mount, its entry saying the part stands on it (foot: "mount"): a foot not on the
//                      declared shape, which the viewer holds and says in words
//   rod-taxon          moving-rod, its entry naming the organism of the viewer's own file (taxon 83333)
//   rod-taxon-none     moving-rod, its entry naming an organism this viewer holds no file for (taxon 562)
//   medium-taxon       bodies-in-medium, each body's entry naming the organism of the viewer's own file (taxon 83333):
//                      it opens drawn by its model (the fixtures themselves name no organism)
//   medium-displays    medium-taxon, each entry showing every display: the stock as a tint of the envelope, the level met
//                      as a level of the cytoplasm, and a rate of each motor (`motor-rate`, invented, its sign in words)
//                      as beads at the motor
//   medium-mixed       bodies-in-medium, body 4's part 2's mount 100 nm off its rod with its foot on it: 31 bodies are
//                      drawn by their models and body 4 by its declared shape, and the card says why
//   rod-motors         moving-rod, its entry naming the organism of the viewer's own file (taxon 83333), each part's angle
//                      written again so that its motor stops, reverses and starts (rodMotor: a 32nd of a turn each step
//                      of 1/128 s, 4 turns a second, forwards, backwards or not at all): part 0 forwards throughout; part 1
//                      stops at step 64, turns back from 96 and forwards again from 160; part 2 turns back from 32 to 48
//                      and stops from 200 to the end; part 3 stands still to step 32, turns forwards to 128 and back to the
//                      end; part 4 turns back for two steps from 100, shorter than a change of form takes. Its parts' state
//                      track is the fixture's and no longer says what the angles do: its entry binds it no more (the threads
//                      wear their own dress), and the threads' forms must follow the angles, never the state's words
//                      (VIEWER_AND_PACKAGER.md, section 19), which the checks hold with a fault planted
//   medium-motors      bodies-in-medium, each entry naming the organism of the viewer's own file, each part's angle written
//                      again (mediumMotor, at the fixture's 4 + k turns a second), every body alike: all forwards to 0.5 s;
//                      part 2 alone back to 0.75 s (one reversed while the others run); all back to 1 s; all standing still
//                      to 1.25 s; all forwards again from there. (The fixture itself has bodies reversed while others run.)
//                      Its drive's setting and its parts' state are the fixture's, unbound, as for rod-motors
//   medium-boxed       medium-taxon, the medium given a see-through box as its own recorded shape, about its whole field's
//                      grid and so about every body: a press and a hover meet each body inside it, the box only where
//                      nothing else lies under the pointer, and the box under the pointer is outlined by its rim alone
//   populations-posed  populations, with a pose track of its bodies (`poses`: each member's place, the fixture's own,
//                      and a turn about the world's z by (k + 1)(n + 1)/5 of a half turn for member k at saved sample n
//                      of its epoch, written with w below naught for each odd member) and a box of the population
//                      placed by it (`body-boxes`), each member turned by its recorded pose
//   populations-pose-only  the same with no position track of the bodies, and so none of the arrows it places: a member's
//                      place, its path, its trail and its lineage read from the pose track alone
//
// Written for the checks only, and never committed: each is made in a scratch folder. A folder that is there already is
// not written again, and nothing is deleted.

import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { cpSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";

export const BODY_VARIANTS = Object.freeze({
  "rod-contrary": "moving-rod",
  "rod-placed": "moving-rod",
  "rod-off-foot": "moving-rod",
  "rod-taxon": "moving-rod",
  "rod-taxon-none": "moving-rod",
  "medium-mixed": "bodies-in-medium",
  "medium-taxon": "bodies-in-medium",
  "medium-displays": "bodies-in-medium",
  "rod-motors": "moving-rod",
  "medium-motors": "bodies-in-medium",
  "medium-boxed": "bodies-in-medium",
  "populations-posed": "populations",
  "populations-pose-only": "populations",
});
/** The fixtures the variants are made from: each written by the fixture tool before any is made. */
export const BODY_FIXTURES = Object.freeze([...new Set(Object.values(BODY_VARIANTS))]);
const MANIFEST = "experiment_package.json";
const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));
const writeJson = (file, data) => writeFileSync(file, `${JSON.stringify(data, null, 1)}\n`);

/** Each run's view of an unpacked fixture rewritten by `edit(view, run)` (in place). */
function editViews(folder, edit) {
  const manifest = readJson(path.join(folder, MANIFEST));
  for (const run of manifest.runs) {
    const file = path.join(folder, run.view), view = readJson(file);
    edit(view, run, folder);
    writeJson(file, view);
  }
  return manifest;
}

/**
 * The array `from` of a run's index (`arrays`, as read) copied as the array `id`, over bytes of its own: each chunk's bytes
 * written again into a data file of the copy's own beside the fixture's, for no chunk shares bytes of a data file with
 * another (F3 of the search, agreed by the lead on 10 December 2026: both validators refuse it as chunk.bounds).
 */
function ownCopy(folder, run, arrays, from, id) {
  const base = path.join(folder, path.dirname(run.source_arrays)), resource = `data/${id}-${run.run_id}.bin`, parts = [];
  let offset = 0;
  const chunks = arrays.arrays[from].chunks.map((chunk) => {
    const { source } = chunk;
    if (source.kind !== "raw") throw new Error(`${from}: only an array of raw bytes is copied`);
    const bytes = readFileSync(path.join(base, source.resource)).subarray(source.byte_offset, source.byte_offset + source.byte_length);
    parts.push(bytes);
    const own = { ...chunk, source: { ...source, resource, byte_offset: offset } };
    offset += bytes.length;
    return own;
  });
  const data = Buffer.concat(parts);
  writeFileSync(path.join(base, resource), data);
  arrays.resources[resource] = { byte_length: data.length, sha256: createHash("sha256").update(data).digest("hex") };
  arrays.arrays[id] = { ...arrays.arrays[from], array_id: id, chunks };
}

/**
 * What rod-motors' part k's motor does through the step of 1/128 s that starts at step n: +1 forwards, -1 backwards, 0
 * standing still (the variant's own rule, written by hand in the checks).
 */
export function rodMotor(k, n) {
  if (k === 1) return n < 64 ? 1 : n < 96 ? 0 : n < 160 ? -1 : 1;
  if (k === 2) return n >= 32 && n < 48 ? -1 : n >= 200 ? 0 : 1;
  if (k === 3) return n < 32 ? 0 : n < 128 ? 1 : -1;
  if (k === 4) return n >= 100 && n < 102 ? -1 : 1;
  return 1;
}
/** How far rod-motors' motors turn a step, forwards: a 32nd of a turn. */
export const ROD_MOTOR_STEP = (2 * Math.PI) / 32;

/**
 * What medium-motors' body b's part k's motor does through the saved interval (1/16 s) that starts at time t: +1, -1 or 0.
 * Every body alike, in five stretches: all forwards to 0.5 s; part 2 alone back to 0.75 s (one reversed while the others
 * run); all back to 1 s; all standing still to 1.25 s; all forwards again from there.
 */
export function mediumMotor(b, k, t) {
  void b;
  if (t < 0.5) return 1;
  if (t < 0.75) return k === 2 ? -1 : 1;
  if (t < 1) return -1;
  if (t < 1.25) return 0;
  return 1;
}

/**
 * The parts' state no longer bound by the body models' entries (their `state_track_id`, and the place that tints the
 * threads by it), since it no longer says what the angles written again do: the track stays in the run, unbound, and the
 * threads wear their own dress. The checks still read it (a form taken from its words is a fault they plant).
 */
function unbindState(view) {
  for (const model of view.body_models) {
    for (const part of model.ports.turning) delete part.state_track_id;
    model.ports.places = model.ports.places.filter((item) => item.track_id !== "part-state");
  }
}

/**
 * Each phase track's angle of a run's view written again from a rule (`turns(trackId, row, time)`: how far the angle moves
 * from that saved row to the next, signed), over bytes of its own beside the fixture's: a new array for each, the track's
 * segment naming it. The angle starts at naught and is unwrapped.
 */
function rewritePhases(view, run, folder, turns) {
  const arraysFile = path.join(folder, run.source_arrays), arrays = readJson(arraysFile), base = path.join(folder, path.dirname(run.source_arrays)), parts = [];
  let offset = 0;
  const resource = `data/motors-${run.run_id}.bin`;
  for (const track of view.tracks.filter((item) => item.kind === "phase")) {
    if (track.segments.length !== 1) throw new Error(`${track.track_id}: only a phase track of one segment is written again`);
    // The fixture's rows are evenly spaced over its one chunk: row n at its first time and n steps of its spacing.
    const segment = track.segments[0], from = arrays.arrays[segment.arrays.value], chunk = from.chunks[0];
    const rows = from.shape[0], dt = (chunk.time_max_s - chunk.time_min_s) / (rows - 1), values = new Float64Array(rows);
    for (let n = 0; n + 1 < rows; n += 1) values[n + 1] = values[n] + turns(track.track_id, n, chunk.time_min_s + n * dt);
    const bytes = Buffer.from(values.buffer), id = `${track.track_id}-motors`;
    parts.push(bytes);
    arrays.arrays[id] = { ...from, array_id: id, chunks: [{ source: { kind: "raw", resource, byte_offset: offset, byte_length: bytes.length }, row_start: 0, row_count: rows, time_min_s: chunk.time_min_s, time_max_s: chunk.time_max_s }] };
    offset += bytes.length;
    segment.arrays.value = id;
  }
  const data = Buffer.concat(parts);
  writeFileSync(path.join(base, resource), data);
  arrays.resources[resource] = { byte_length: data.length, sha256: createHash("sha256").update(data).digest("hex") };
  writeJson(arraysFile, arrays);
}

/** A frame's phase attachment's mount moved `by` along the way out of the rod at it (a rod about the frame's x axis). */
function moveOut(view, frameId, by) {
  const frame = view.frames.find((item) => item.frame_id === frameId), at = frame.phase_attachment.mount.position, out = Math.hypot(at[1], at[2]);
  frame.phase_attachment.mount.position = [at[0], at[1] + (by * at[1]) / out, at[2] + (by * at[2]) / out];
}

const EDITS = {
  "rod-contrary": (view, run, folder) => {
    const model = view.body_models[0], shape = view.representations.find((item) => item.representation_id === "rod-shape");
    view.representations.push({ ...shape, representation_id: "rod-envelope", radius: 530.0, origin: { ...shape.origin, says: "Invented numbers: the rod's outer surface, as a model that has one would state it." } });
    model.ports.shape = { representation_id: "rod-envelope", stands_for: "outer_surface" };
    model.ports.turning = model.ports.turning.slice(0, 4).map((part) => ({ ...part, leaves: "-axis" }));
    // The mode reads the state's numbers, as an array of its own over bytes of its own (an array is named by one track,
    // and no chunk shares bytes with another).
    const arraysFile = path.join(folder, run.source_arrays), arrays = readJson(arraysFile);
    ownCopy(folder, run, arrays, "part-state-values", "part-mode-values");
    writeJson(arraysFile, arrays);
    const state = view.tracks.findIndex((track) => track.track_id === "part-state"), named = view.tracks[state];
    view.tracks.splice(state, 0, { ...named, track_id: "part-mode", label: "Mode", quantity: { ...named.quantity, meaning: "An invented mode of each turning part", categories: { 0: "calm", 1: "busy" } }, segments: named.segments.map((segment) => ({ ...segment, arrays: { ...segment.arrays, value: "part-mode-values" } })) });
  },
  "rod-placed": (view) => {
    moveOut(view, "part-2-frame", 100);
    view.body_models[0].ports.turning[2].foot = "placed";
  },
  "rod-off-foot": (view) => moveOut(view, "part-2-frame", 100),
  "rod-taxon": (view) => (view.body_models[0].taxon = 83333),
  "rod-taxon-none": (view) => (view.body_models[0].taxon = 562),
  "medium-mixed": (view) => moveOut(view, "body-3-part-1-frame", 100),
  "medium-taxon": (view) => view.body_models.forEach((model) => (model.taxon = 83333)),
  "medium-displays": (view, run, folder) => {
    // A rate of each motor, signed, written beside the fixture's own arrays: 100 cos(pi (n + k) / 5) Hz at sample n of part k.
    const arraysFile = path.join(folder, run.source_arrays), arrays = readJson(arraysFile), state = view.tracks.find((track) => track.track_id === "part-state");
    const of = arrays.arrays["part-state-values"], [samples, parts] = of.shape, block = new Float64Array(samples * parts), resource = `data/rates-${run.run_id}.bin`;
    for (let n = 0; n < samples; n += 1) for (let k = 0; k < parts; k += 1) block[n * parts + k] = 100 * Math.cos((Math.PI * (n + k)) / 5);
    const data = Buffer.from(block.buffer), chunk = of.chunks[0];
    writeFileSync(path.join(folder, path.dirname(run.source_arrays), resource), data);
    arrays.resources[resource] = { byte_length: data.length, sha256: createHash("sha256").update(data).digest("hex") };
    arrays.arrays["motor-rate-values"] = { array_id: "motor-rate-values", dtype: "float64", byte_order: "little", order: "C", shape: [samples, parts], axes: ["sample", "entity"], index_maps: {}, chunks: [{ source: { kind: "raw", resource, byte_offset: 0, byte_length: data.length }, row_start: 0, row_count: samples, time_min_s: chunk.time_min_s, time_max_s: chunk.time_max_s, value_min: Math.min(...block), value_max: Math.max(...block) }] };
    writeJson(arraysFile, arrays);
    view.tracks.push({ track_id: "motor-rate", kind: "quantity", label: "Motor rate", entity_ids: state.entity_ids, stream_id: state.stream_id, quantity: { meaning: "An invented rate at which each turning part's motor turns", unit: "Hz", role: "rate", sign: "Positive where the motor turns counter-clockwise, seen from outside the cell" }, segments: [{ segment_id: "s0", arrays: { value: "motor-rate-values" }, interpolation: { value: "hold" } }], origin: { kind: "simulated", provider_ref: "fixture", says: "Invented numbers, written as a model's output would be." } });
    for (const model of view.body_models) {
      model.taxon = 83333;
      model.ports.places = model.ports.places.map((item) => (item.track_id === "level-met" ? { ...item, place: "cytoplasm", display: "level" } : item));
      model.ports.places.push({ track_id: "stock", place: "envelope", display: "tint" }, { track_id: "motor-rate", place: "motor", display: "beads" });
    }
  },
  "rod-motors": (view, run, folder) => {
    view.body_models[0].taxon = 83333;
    unbindState(view);
    // part-k-phase: part k's motor by the variant's rule, a 32nd of a turn a step (moving-rod's steps of 1/128 s).
    rewritePhases(view, run, folder, (id, n) => rodMotor(Number(/^part-(\d+)-phase$/.exec(id)[1]), n) * ROD_MOTOR_STEP);
  },
  "medium-motors": (view, run, folder) => {
    view.body_models.forEach((model) => (model.taxon = 83333));
    unbindState(view);
    // body-b-part-k-phase: 4 + k turns a second, as the fixture's, by the variant's rule through each saved interval.
    rewritePhases(view, run, folder, (id, n, time) => {
      const [, b, k] = /^body-(\d+)-part-(\d+)-phase$/.exec(id).map(Number);
      return mediumMotor(b, k, time) * 2 * Math.PI * (4 + k) * (1 / 16);
    });
  },
  "medium-boxed": (view) => {
    view.body_models.forEach((model) => (model.taxon = 83333));
    // The medium's own shape: a see-through box about its whole field's grid, every body inside it.
    const grid = view.fields.find((field) => field.entity_id === "medium").epochs[0].grid, high = grid.low.map((low, k) => low + grid.shape[k] * grid.spacing[k]);
    view.representations.push({ representation_id: "medium-box", entity_id: "medium", frame_id: "world", kind: "box", size: high.map((h, k) => h - grid.low[k]), position: high.map((h, k) => (h + grid.low[k]) / 2), see_through: true, origin: { kind: "simulated", provider_ref: "fixture", says: "Invented numbers: the walls of the chamber the medium fills." } });
    if (!view.required_capabilities.includes("shape_forms@1")) view.required_capabilities.push("shape_forms@1");
  },
  "populations-posed": (view, run, folder) => posed(view, run, folder),
  "populations-pose-only": (view, run, folder) => {
    posed(view, run, folder);
    view.tracks = view.tracks.filter((track) => track.track_id !== "places");
    view.representations = view.representations.filter((shape) => shape.position_track_id !== "places");
    // An event's continuity names the places no more: the pose's place is broken at the division instead.
    if (Array.isArray(view.events)) for (const event of view.events) event.continuity = (event.continuity ?? []).map((item) => (item.track_id === "places" ? { ...item, track_id: "poses" } : item));
  },
};

/** A turn about the world's z by `angle`, as [x, y, z, w], written with w below naught where `flip`: the same turn. */
const aboutZ = (angle, flip) => {
  const q = [0, 0, Math.sin(angle / 2), Math.cos(angle / 2)];
  return flip ? q.map((value) => -value) : q;
};

/**
 * What member k of an epoch is turned by at its saved sample n (the variant's own rule, written by hand in the checks):
 * a turn about z by (k + 1)(n + 1) pi / 5, written with w below naught for each odd k. `k` is its row of the epoch's table.
 */
export const posedTurn = (k, n) => aboutZ(((k + 1) * (n + 1) * Math.PI) / 5, k % 2 === 1);

/** The population's pose track and its box, with their orientation arrays written beside the fixture's own. */
function posed(view, run, folder) {
  const arraysFile = path.join(folder, run.source_arrays), arrays = readJson(arraysFile), places = view.tracks.find((track) => track.track_id === "places");
  const values = [];
  const resource = `data/turns-${run.run_id}.bin`;
  let offset = 0;
  const segments = places.segments.map((segment) => {
    const of = arrays.arrays[segment.arrays.value], [samples, members] = of.shape, id = `turns-${segment.segment_id}`;
    const block = new Float64Array(samples * members * 4);
    for (let n = 0; n < samples; n += 1) for (let k = 0; k < members; k += 1) block.set(posedTurn(k, n), 4 * (n * members + k));
    const bytes = Buffer.from(block.buffer);
    const chunk = of.chunks[0];
    arrays.arrays[id] = { array_id: id, dtype: "float64", byte_order: "little", order: "C", shape: [samples, members, 4], axes: ["sample", "entity", "xyzw"], index_maps: { xyzw: ["x", "y", "z", "w"] }, chunks: [{ source: { kind: "raw", resource, byte_offset: offset, byte_length: bytes.length }, row_start: 0, row_count: samples, time_min_s: chunk.time_min_s, time_max_s: chunk.time_max_s }] };
    values.push(bytes);
    offset += bytes.length;
    // The places and their mask, the fixture's own numbers, as arrays of their own over bytes of their own (an array is
    // named by one track, and no chunk shares bytes with another).
    const place = `pose-${segment.arrays.value}`, valid = `pose-${segment.arrays.validity}`;
    ownCopy(folder, run, arrays, segment.arrays.value, place);
    ownCopy(folder, run, arrays, segment.arrays.validity, valid);
    return { segment_id: segment.segment_id, topology_epoch: segment.topology_epoch, arrays: { position: place, orientation: id, validity: valid }, interpolation: { position: "linear", orientation: "slerp", max_gap_s: segment.interpolation.max_gap_s, basis: "Invented: each body moves at a constant velocity and turns at a constant rate between samples" } };
  });
  const data = Buffer.concat(values);
  writeFileSync(path.join(folder, path.dirname(run.source_arrays), resource), data);
  arrays.resources[resource] = { byte_length: data.length, sha256: createHash("sha256").update(data).digest("hex") };
  writeJson(arraysFile, arrays);
  view.tracks.push({ track_id: "poses", kind: "rigid_pose", label: "Where the bodies are and how each is turned", population_id: places.population_id, parent_frame_id: places.frame_id, stream_id: places.stream_id, origin: places.origin, segments });
  view.representations.push({ representation_id: "body-boxes", population_id: places.population_id, frame_id: places.frame_id, kind: "box", size: [3.0, 1.0, 0.5], pose_track_id: "poses", origin: { kind: "illustrative", says: "Drawn for the picture: each body's place and turn are recorded, and the box's size is the picture's." } });
  for (const name of ["shape_forms@1"]) if (!view.required_capabilities.includes(name)) view.required_capabilities.push(name);
}

/**
 * Write the variants `names` under `packages`/<name>, each from its fixture as the fixture tool wrote it under
 * `fixtures` (unpacked), by way of `work`/<name> (the rewritten fixture), packed by the packager. Returns each variant's
 * packed folder. A variant whose packed folder is there already is taken as it is.
 */
export function writeBodyPackages(root, fixtures, work, packages, names = Object.keys(BODY_VARIANTS)) {
  const out = {};
  for (const name of names) {
    const base = BODY_VARIANTS[name];
    if (!base) throw new Error(`no body package ${JSON.stringify(name)}: ${Object.keys(BODY_VARIANTS).join(", ")}`);
    const packed = path.join(packages, name), unpacked = path.join(work, name);
    out[name] = packed;
    if (existsSync(packed)) continue;
    if (!existsSync(unpacked)) {
      cpSync(path.join(fixtures, base), unpacked, { recursive: true });
      const manifest = editViews(unpacked, EDITS[name]);
      if ((name.startsWith("populations-pose") || name === "medium-boxed") && !manifest.required_capabilities.includes("shape_forms@1")) manifest.required_capabilities.push("shape_forms@1");
      manifest.experiment = { ...manifest.experiment, id: `${manifest.experiment.id}-${name}`, title: `${manifest.experiment.title}: ${name} (a check's own package)` };
      writeJson(path.join(unpacked, MANIFEST), manifest);
    }
    const done = spawnSync("python3", ["-I", path.join(root, "tools", "pack_replay.py"), unpacked, packed], { encoding: "utf8" });
    if (done.status !== 0) throw new Error(`the packager refused ${name}: ${(done.stderr || done.stdout).slice(-2000)}`);
  }
  return out;
}
