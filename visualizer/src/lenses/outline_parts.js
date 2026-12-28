// Organs and bodies, drawn as outlines from a species' shape file
// (schema/SPECIES_SHAPES.md). Nothing here belongs to one species: a shape file lists
// parts, each a loft (a body of oval section along a middle line), lines or small discs,
// and a level of a species names which of them are its own and which are its surroundings.
// Outlines are placeholders: nothing at these scales is simulated.
//
// Units: micrometres, in the shape file's own frame (x along the body from its front, y up,
// z across). The lens puts the frame where the species' sheet of cells lies on the body.

import * as THREE from "../three.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { instanced } from "./cell_parts.js";

const UP = new THREE.Vector3(0, 1, 0);
const pairs = (points, out, closed = false) => {
  for (let index = 0; index + 1 < points.length; index++) out.push(points[index], points[index + 1]);
  if (closed && points.length > 2) out.push(points[points.length - 1], points[0]);
};
const lineGeometry = (segments) => new THREE.BufferGeometry().setFromPoints(segments);

/**
 * Lines as broad in the page's own pixels at every level and in every browser (a line of WebGL's own is one of the picture's pixels wide, whatever
 * that is). `positions`: x, y, z of both ends of each piece of line. Never pressed.
 */
export function broadLines(positions, { width, ...how }) {
  const lines = new LineSegments2(new LineSegmentsGeometry().setPositions(positions), new LineMaterial({ transparent: true, depthWrite: false, toneMapped: false, linewidth: width, ...how }));
  lines.raycast = () => {};
  return lines;
}
/** How broad an outline's lines are, in the page's pixels. */
export const LINE = 1.4;
/** What a line of it under words counts for (body_words.js), a solid figure being 1: a longer way to the ring is better than words with a line through them.
 * The pale lines of what lies round the level's own parts count for less: where words must cross a line, they cross one of those. */
export const UNDER = 4;
const ROUND = 1.5;

const vector = (xyz) => new THREE.Vector3(xyz[0], xyz[1], xyz[2]);

/** A loft's stations: the point on its middle line, its half width and half height, any flap, and the direction across it. */
function stationsOf(part) {
  const stations = part.stations.map((values) => ({
    point: vector(values),
    hw: values[3],
    hh: values[4],
    flap: values.length >= 6 ? values[5] : 0,
    out: values.length === 8 ? new THREE.Vector3(values[6], 0, values[7]) : null,
  }));
  stations.forEach((station, index) => {
    if (station.out) return;
    // Across the part: level, and at right angles to the way its middle line runs here.
    const run = stations[Math.min(stations.length - 1, index + 1)].point.clone().sub(stations[Math.max(0, index - 1)].point).setY(0);
    if (run.lengthSq() === 0) run.set(1, 0, 0);
    run.normalize();
    station.out = new THREE.Vector3(-run.z, 0, run.x);
  });
  return stations;
}

/** A point of a loft's surface at a station: angle 0 on its right edge, a quarter turn on its top. */
function surface(station, angle) {
  const side = Math.cos(angle);
  return station.point
    .clone()
    .addScaledVector(UP, station.hh * Math.sin(angle))
    .addScaledVector(station.out, (station.hw + station.flap * Math.pow(Math.abs(side), 6)) * side);
}

/** The station a fraction of the way along a straight loft, between the two it lies between. */
function between(stations, fraction) {
  const first = stations[0].point.x, last = stations[stations.length - 1].point.x;
  const x = first + (last - first) * fraction;
  let index = 1;
  while (index < stations.length - 1 && (last > first ? stations[index].point.x < x : stations[index].point.x > x)) index++;
  const a = stations[index - 1], b = stations[index];
  const t = b.point.x === a.point.x ? 0 : (x - a.point.x) / (b.point.x - a.point.x);
  const mix = (p, q) => p + (q - p) * t;
  return { point: a.point.clone().lerp(b.point, t), hw: mix(a.hw, b.hw), hh: mix(a.hh, b.hh), flap: mix(a.flap, b.flap), out: a.out.clone().lerp(b.out, t).normalize() };
}

/** Everything a loft can be drawn as: its outline from above, its wire, its fill and its unseen skin. */
function loftShapes(part) {
  const stations = stationsOf(part);
  // The outline seen from above: along one edge and back along the other.
  const rights = stations.map((station) => surface(station, 0));
  const lefts = stations.map((station) => surface(station, Math.PI).setY(station.point.y)).reverse();
  const loop = [];
  for (const point of [...rights, ...lefts]) if (!loop.length || loop[loop.length - 1].distanceToSquared(point) > 1e-12) loop.push(point);
  if (loop.length > 2 && loop[0].distanceToSquared(loop[loop.length - 1]) < 1e-12) loop.pop();
  const edge = [];
  pairs(loop, edge, true);
  // Rings round it and lines along it.
  const wire = [];
  const rings = part.rings;
  if (rings?.step) {
    for (let t = rings.from ?? 0; t < (rings.to ?? 1); t += rings.step) {
      const station = between(stations, t);
      pairs(Array.from({ length: rings.points }, (_, step) => surface(station, (step / rings.points) * Math.PI * 2)), wire, true);
    }
  } else if (rings?.every) {
    stations.forEach((station, index) => {
      if (index % rings.every === (rings.first ?? 0)) pairs(Array.from({ length: rings.points }, (_, step) => surface(station, (step / rings.points) * Math.PI * 2)), wire, true);
    });
  }
  for (const turn of part.lines || []) pairs(stations.map((station) => surface(station, turn * Math.PI)), wire);
  // A skin of triangles over the stations: it is never drawn, only clicked.
  let skin = null;
  if (part.pick) {
    const around = part.pick, corners = [], faces = [];
    for (const station of stations) for (let step = 0; step < around; step++) corners.push(surface(station, (step / around) * Math.PI * 2));
    for (let row = 0; row + 1 < stations.length; row++) {
      for (let step = 0; step < around; step++) {
        const a = row * around + step, b = row * around + ((step + 1) % around);
        faces.push(a, a + around, b, b, a + around, b + around); // wound to face outwards
      }
    }
    skin = new THREE.BufferGeometry().setFromPoints(corners);
    skin.setIndex(faces);
  }
  const level = stations.reduce((sum, station) => sum + station.point.y, 0) / stations.length;
  const fill = () => new THREE.ShapeGeometry(new THREE.Shape(loop.map((point) => new THREE.Vector2(point.x, point.z))), 1).rotateX(Math.PI / 2).translate(0, level, 0);
  return { edge: lineGeometry(edge), wire: wire.length ? lineGeometry(wire) : null, skin, fill, points: [...rights, ...lefts, ...stations.map((station) => surface(station, Math.PI / 2)), ...stations.map((station) => surface(station, -Math.PI / 2))] };
}

/** The points a part reaches, for working out where a level lies when the species does not say. */
function reachOf(part) {
  if (part.kind === "loft") return loftShapes(part).points;
  if (part.kind === "lines") return part.paths.flatMap((path) => path.points.map(vector));
  return part.at.map(vector);
}

/**
 * Where a level lies and how the camera frames it: from the species' level where it says,
 * and from the size of the level's own parts where it does not.
 */
export function outlineFrame(level, shape) {
  const mine = ownParts(level, shape);
  const box = new THREE.Box3().setFromPoints(mine.flatMap(reachOf));
  const size = box.getSize(new THREE.Vector3());
  const centre = level.centre_um ? vector(level.centre_um) : box.getCenter(new THREE.Vector3());
  const long = Math.max(size.x, size.z, 1), wide = Math.max(Math.min(size.x, size.z), size.y, long * 0.3);
  const view = level.view || {};
  return {
    centre,
    size,
    frame: view.frame_um || [long * 1.5, Math.max(long * 0.96, wide * 2.2)],
    toward: view.toward_um ? vector(view.toward_um) : new THREE.Vector3(),
    azimuth: view.azimuth ?? -0.35,
    polar: view.polar ?? 0.95,
    label: level.label_um ? vector(level.label_um) : new THREE.Vector3(0, size.y / 2 + long * 0.03, -size.z / 2 - long * 0.06),
  };
}

const named = (part, names) => names.includes(part.name) || (part.group && names.includes(part.group));
const ownParts = (level, shape) => (level.shape.parts ? shape.parts.filter((part) => named(part, level.shape.parts)) : shape.parts);

/** Where the shape file's frame lies in the world: the species' sheet rests on the body at `tissue_on`. */
export function outlineOrigin(shape) {
  const on = shape.tissue_on;
  return on ? new THREE.Vector3(-on.at_um[0], -on.at_um[1] - (on.clearance_um ?? 0), -on.at_um[2]) : new THREE.Vector3();
}

/**
 * Draws one level of a species as an outline: its own parts bound to the level's entity
 * (so they can be clicked and take its status), and its surroundings faintly, as scenery.
 * `sheet` is the radius of the species' sheet of cells in the world, or 0 where it has none.
 * Returns where the level lies, how to frame it, the notes written beside it and the drawing they are to stand off (`sketch`, as body_words.js takes it: its lines
 * count most, and a body's inside less).
 */
export function buildOutline(ctx, { level, shape, entity, zone, sheet }) {
  const origin = outlineOrigin(shape);
  const frame = outlineFrame(level, shape);
  const centre = frame.centre.clone().add(origin);
  const place = (object) => {
    object.position.copy(origin);
    return object;
  };
  // All that is drawn and pressed of it, so that a figure can take its place (body_stops.js), and how much of its lines there is then.
  const drawn = [], much = { value: 1 }, sketch = [], by = origin.toArray();
  const keep = (object) => (drawn.push(object), object);
  /** The lines of a geometry in a surface of the view's own (its colour and its fade are that one's), broad. */
  const lines = (geometry, plain, weight = UNDER) => {
    const ends = geometry.attributes.position.array;
    if (plain.opacity > 0) sketch.push({ lines: ends, by, weight });
    const object = broadLines(ends, { width: LINE }), { material } = object; // its own, kept here: a pass may have put another in its place while it draws (core/passes.js)
    geometry.dispose();
    object.onBeforeRender = (renderer) => {
      LineSegments2.prototype.onBeforeRender.call(object, renderer);
      material.color.copy(plain.color);
      material.opacity = plain.opacity * much.value;
    };
    return keep(place(object));
  };
  const own = ctx.scale(entity, centre.clone().add(frame.label));
  const mine = ownParts(level, shape);
  // The level's own parts are the whole file's unless it names some; a part named alone is drawn a little stronger.
  const alone = Boolean(level.shape.parts);
  for (const part of mine) {
    const strength = (alone ? part.alone : undefined) ?? part.strength ?? 0.8;
    if (part.kind === "loft") {
      const shapes = loftShapes(part);
      if (shapes.wire) own.add(lines(shapes.wire, own.lineMaterial({ opacity: strength })));
      own.add(lines(shapes.edge, own.lineMaterial({ opacity: (alone ? part.alone : undefined) ?? part.edge ?? strength })));
      if (shapes.skin) {
        own.add(keep(place(new THREE.Mesh(shapes.skin, own.proxyMaterial()))));
        sketch.push({ position: shapes.skin.attributes.position.array, index: shapes.skin.index.array, by, weight: 0.5 });
      }
      if (part.fill) ctx.illustrate(keep(place(new THREE.Mesh(shapes.fill(), ctx.neutral({ opacity: part.fill, side: THREE.DoubleSide })))), zone);
    } else if (part.kind === "lines") {
      const segments = [];
      for (const path of part.paths) pairs(path.points.map(vector), segments, Boolean(path.closed));
      own.add(lines(lineGeometry(segments), own.lineMaterial({ opacity: strength })));
    } else {
      const disc = new THREE.CircleGeometry(part.radius_um, 16).rotateX(-Math.PI / 2);
      sketch.push({ lines: part.at.flatMap((at) => [...at, ...at]), by, weight: UNDER });
      ctx.illustrate(keep(instanced(disc, ctx.neutral({ opacity: strength, colour: "fg", side: THREE.DoubleSide }), part.at.map((at) => ({ position: vector(at).add(origin) })))), zone);
    }
  }
  // Its surroundings: the outline of a part it lies in, faint, so the level is seen where it lies.
  for (const part of shape.parts.filter((item) => named(item, level.shape.context || []) && !mine.includes(item))) {
    if (part.kind !== "loft") continue;
    const shapes = loftShapes(part);
    const faint = part.context || {};
    ctx.illustrate(lines(shapes.edge, ctx.neutralLine({ opacity: faint.edge ?? 0.4 }), ROUND), zone);
    if (faint.fill ?? part.fill) ctx.illustrate(keep(place(new THREE.Mesh(shapes.fill(), ctx.neutral({ opacity: faint.fill ?? 0.06, side: THREE.DoubleSide })))), zone);
  }
  // Where a note would stand, all else alike (`anchor`): its place is found when the stop is come to (body_stops.js).
  const notes = [];
  // What the ring says that shows where the sheet lies and how small it is here (the ring itself is one for both levels: body_stops.js).
  const mark = level.sheet_mark, ring = sheet && mark?.note ? notes.length : null;
  // "roomy" marks a note that is written only where the screen is wide enough for it.
  if (ring !== null) notes.push({ text: mark.note, roomy: Boolean(mark.roomy) });
  for (const item of level.notes || []) {
    const note = typeof item === "string" ? { text: item } : item;
    notes.push({ text: note.text, short: note.short, anchor: centre.clone().add(note.at_um ? vector(note.at_um) : new THREE.Vector3(0, 0, frame.size.z / 2 + frame.frame[0] * 0.05)), roomy: Boolean(note.roomy) });
  }
  return { notes, ring, centre, frame, drawn, much, sketch };
}
