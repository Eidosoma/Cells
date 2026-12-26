// The picture of the units of Cells' law inventory (proteins.js draws it): where each unit stands, and the published shape it wears.
//
// The units stand in a few long pieces of membrane, one above the other, each cut along its front. A unit stands in the cut, so
// that it is seen whole: what of it is outside the cell above the membrane, what crosses it between the two layers, and what is
// inside below. Everything is drawn at one scale (proteins_levels.js, NM). Which unit stands beside which is the picture's order
// and no arrangement of a cell; the neighbouring cell's membrane, the ER's and the mitochondrion's are pieces of their own.
//
// A unit that the inventory assigns to a protein is drawn in a published structure: its own protein's where the Protein Data Bank
// has one, else its nearest relative's, and its panel says whose and what is missing. The catalogue of the Machines names the entry
// (`unit_sizes`: machines_data.js); the surfaces, each stood in its membrane, are one file beside the page (tools/shape_units.py),
// fetched when the picture is first opened. Until it is in, and where it cannot be read, a unit is drawn as its schematic
// (protein_parts.js), as every candidate and every generic law is at all times.

import * as THREE from "../three.js";
import { Catalogue } from "./machines_data.js";
import { loadBeside } from "./protein_shelves.js";
import { NM } from "./proteins_levels.js";

export const SHAPES_FILE = "proteins/units/shapes.json";
export const SHAPES_FORMAT = "cells.visualizer.unit-shapes@1";

// ------------------------------------------------------------ where the units stand

/** For each district: how far its units go above and below the middle of their membrane, how far apart they stand, and which membrane it is. */
export const ROOM = {
  sodium: { up: 6.8, down: 4.4, apart: 13.6 },
  calcium: { up: 11.9, down: 10.2, apart: 14.4 },
  potassium: { up: 5.6, down: 11, apart: 13 },
  hcn: { up: 4.8, down: 7.6, apart: 12.4 },
  leaks: { up: 3.8, down: 3.8, apart: 15.5 },
  pumps: { up: 4, down: 8.8, apart: 12.4 },
  transporters: { up: 3.8, down: 3.8, apart: 12.6 },
  junctions: { up: 11.2, down: 3.4, apart: 18, over: "neighbour" },
  er: { up: 9, down: 4, apart: 16, sheet: "er" },
  mitochondria: { up: 2.6, down: 2.6, apart: 23, sheet: "mitochondria" },
};
/** The rows, from the top: each a list of districts, or [district, from, to] for some of its units. One table for a wide window and one for a tall one. */
const ROWS = {
  wide: [["sodium", "calcium"], [["potassium", 0, 12]], [["potassium", 12, 16], "hcn", "leaks", "pumps"], ["transporters", "junctions", "er", "mitochondria"]],
  tall: [["sodium", "hcn"], [["potassium", 0, 8]], [["potassium", 8, 16]], [["calcium", 0, 5], "pumps"], [["calcium", 5, 9], "transporters"], ["leaks", "er"], ["junctions", "mitochondria"]],
};
const DEEP = 20; // how far back a piece of membrane goes from its cut
const END = 3; // from the outermost unit's own room to the piece's end
const BESIDE = 5, APART = 12; // between two districts on one piece, and between two pieces
const UNDER = { wide: 8.5, tall: 12 }; // between what hangs below one row and what stands above the next: room for their names, larger beside the picture in a tall window
const STEP = 5; // each row stands so much nearer than the one above it

/**
 * Where everything stands, for districts { id, units: [ids] } and a wide or a tall window: { places: Map unit id -> { x, y, z },
 * sheets: [{ name, x, y, z, width, depth }], tags: [{ district, x, y, z }], bounds, corners: [[x, y, z]] }, nanometres; a piece of
 * membrane's x, y and z are its middle's, and the corners are those a view that shows all of it must hold. Every row is as wide as the widest, its units spread to fill it.
 */
export function layoutUnits(districts, { wide = true } = {}) {
  const held = new Map(districts.map((district) => [district.id, district.units])), taken = new Set();
  const shape = wide ? "wide" : "tall", rows = [...ROWS[shape]];
  // A district no row names (a scene of another day) stands in a row of its own below.
  for (const id of held.keys()) if (!rows.flat().some((part) => (Array.isArray(part) ? part[0] : part) === id)) rows.push([id]);
  const laid = rows.map((row) => {
    const parts = row.flatMap((part) => {
      const [id, from = 0, to = Infinity] = [].concat(part), units = (held.get(id) || []).filter((unit, at) => at >= from && at < to && !taken.has(unit));
      for (const unit of units) taken.add(unit);
      return units.length ? [{ id, units, room: ROOM[id] || { up: 7, down: 7, apart: 14 } }] : [];
    });
    // What the rows leave of a district (more units than the table was made for) stands with its last part.
    const gaps = parts.map((part, at) => (!at ? 0 : (part.room.sheet || "") === (parts[at - 1].room.sheet || "") ? BESIDE : APART));
    return { parts, gaps, own: parts.reduce((sum, part) => sum + part.units.length * part.room.apart, 0), between: gaps.reduce((a, b) => a + b, 0) };
  }).filter((row) => row.parts.length);
  for (const [id, units] of held) {
    const last = laid.flatMap((row) => row.parts.map((part) => ({ row, part }))).filter(({ part }) => part.id === id).at(-1);
    for (const unit of units) if (last && !taken.has(unit)) (last.part.units.push(unit), (last.row.own += last.part.room.apart), taken.add(unit));
  }
  const across = Math.max(...laid.map((row) => row.own + row.between)), places = new Map(), sheets = [], tags = [];
  let y = 0;
  laid.forEach((row, index) => {
    const up = Math.max(...row.parts.map((part) => part.room.up)), down = Math.max(...row.parts.map((part) => part.room.down));
    if (index) y -= up;
    const z = index * STEP, spread = Math.min(1.45, (across - row.between) / row.own);
    let x = -(row.own * spread + row.between) / 2;
    row.parts.forEach((part, at) => {
      x += row.gaps[at];
      const apart = part.room.apart * spread, width = part.units.length * apart, name = part.room.sheet || "plasma", before = sheets.findLast((sheet) => !sheet.over);
      part.units.forEach((unit, n) => places.set(unit, { x: x + (n + 0.5) * apart, y, z }));
      if (at && before.name === name) before.to = x + width + END;
      else sheets.push({ name, from: x - END, to: x + width + END, y, z });
      if (part.room.over) sheets.push({ name: part.room.over, over: true, from: x + 0.5, to: x + width - 0.5, y: y + 7.6, z });
      // In a tall window the names are large beside the pieces: two of one row step away from each other.
      const aside = wide || row.parts.length < 2 ? 0 : at ? 4 : -11;
      tags.push({ district: part.id, x: x + width / 2 + aside, y: y - part.room.down - (wide ? 1.5 : 3), z: z + 3 });
      x += width;
    });
    row.y = y;
    y -= down + UNDER[shape];
  });
  const last = laid.at(-1), high = Math.max(...laid[0].parts.map((part) => part.room.up)), low = last.y - Math.max(...last.parts.map((part) => part.room.down));
  return {
    places,
    sheets: sheets.map(({ name, from, to, y: at, z }) => ({ name, x: (from + to) / 2, y: at, z: z - DEEP / 2, width: to - from, depth: DEEP })),
    tags,
    corners: laid.flatMap(({ y: at, parts }, index) => {
      const from = Math.min(...sheets.filter((sheet) => sheet.y === at).map((sheet) => sheet.from)), to = Math.max(...sheets.filter((sheet) => sheet.y === at).map((sheet) => sheet.to)), z = index * STEP;
      return [[from, at, z], [to, at, z], [from, at + 3, z - DEEP], [to, at + 3, z - DEEP], [0, at + Math.max(...parts.map((part) => part.room.up)) + 3, z], [0, at - Math.max(...parts.map((part) => part.room.down)) - 3, z + 3]];
    }),
    bounds: { minX: -across / 2 - END, maxX: across / 2 + END, minY: low - 3.5, maxY: high + 4, minZ: -DEEP, maxZ: (laid.length - 1) * STEP + 5 },
  };
}

// ------------------------------------------------------------ the published shapes

/** How the subunits of a structure are told apart: its largest chains in two shades, one beside the other round its axis, and those that go with them in two lighter ones; `second` for the other half of a channel of two kinds. */
/** What the published shapes may take, by the form of the units that wear them: how far up, down and out from the middle of a membrane, in nanometres. A test holds the file to it, so that room is kept for a shape that is not in yet. */
export const WORN = { chain: { top: 11.8, bottom: -10.1, radius: 7 }, ring: { top: 5.7, bottom: -11, radius: 6 }, junction: { top: 10.9, bottom: -3.3, radius: 4.2 } };

const SHADES = { main: [0.04, -0.2], beside: [0.46, 0.3], second: [0.5, 0.32] };

export class UnitShapes {
  constructor(scene) {
    this.catalogue = new Catalogue(scene.catalogue || {}, scene);
    this.pack = null; // the file, once it is in
    this.failed = null; // why it is not
    this.built = new Map(); // a shape's name -> its places, facings and surfaces, and `worn`: a geometry for each way it is coloured
  }

  /** The structure that stands for a unit, as the catalogue has it: { name, size }, or null: a unit assigned in source alone wears one. */
  of(unit) {
    if (unit.mapping !== "assigned") return null;
    const size = this.catalogue.unitSize(unit, this.catalogue.reference), name = /^shapes\/animals\.([a-z0-9-]+)\.json$/.exec(size?.surface?.file || "")?.[1];
    return name ? { name, size } : null;
  }

  /**
   * What is drawn for a unit, in words: { said, one sentence on how its shape was come by; lines, whose it is and what is missing from
   * it; label and detail, what stands at their head; links }. Nothing here is of the law: the engine models no structure.
   */
  words(unit) {
    const { size } = this.of(unit) || {}, plain = (label, said) => ({ label, detail: "", said, lines: [], links: [] });
    if (unit.mapping === "generic") return plain("A plain stand-in", "The law names no protein, so there is no protein's shape to draw: a plain grey form stands for it, the same for all of its kind.");
    if (unit.mapping === "candidate") return plain("A schematic", "The source names no protein: the candidate's subunits are drawn, clear and by their number alone. It is no measured shape.");
    if (!size) return plain("A schematic", "Its subunits are drawn by their number alone. It is no measured shape.");
    const entry = size.entry.replace(/-assembly.*/, ""), stand = size.stand_in, [low, high] = size.modelled.map((share) => Math.round(100 * share));
    const links = [{ text: `Protein Data Bank ${entry}`, url: `https://www.rcsb.org/structure/${entry}` }];
    const said = stand ? `This is not a structure of ${stand.not}: what stands here is ${stand.stands} (Protein Data Bank entry ${entry}), an approximation for this unit.` : `The viewer's own smooth surface of Protein Data Bank entry ${entry}, a structure of this protein from ${size.of}.`;
    return {
      label: stand ? "Its nearest relative's structure" : "A published structure",
      detail: `${entry} · ${size.of}`,
      said: this.pack || !this.failed ? said : `${said} It could not be fetched just now: a schematic is drawn in its place.`,
      lines: [
        stand?.why,
        `Of the entry: ${size.note}.`,
        unit.form.hetero ? "Its two halves are coloured apart because the unit's are of two connexins; the structure's are not." : null,
        `The entry holds ${low === high ? `${low}%` : `${low} to ${high}%`} of the sequence ${size.kinds > 1 ? `of each of its ${size.kinds} kinds of chain` : "of its one kind of chain"}; what it lacks is not drawn.`,
        "How high it stands in the membrane is the viewer's estimate, from where its oily surface lies. No entry states it.",
      ].filter(Boolean),
      links,
    };
  }

  /** The room a unit takes however it is drawn: that of its schematic (`reach`), and of a published shape where it is to wear one. */
  roomFor(unit, reach) {
    const most = this.of(unit) ? WORN[unit.form.shape] : null;
    return most ? { top: Math.max(reach.top, most.top), bottom: Math.min(reach.bottom, most.bottom), radius: Math.max(reach.radius, most.radius) } : reach;
  }

  /** Its words where a protein that is listed with it is drawn as it. */
  wornBy(unit) {
    const { size } = this.of(unit), entry = size.entry.replace(/-assembly.*/, ""), stand = size.stand_in;
    const whose = stand ? `not a structure of ${stand.not}, but ${stand.stands} (Protein Data Bank entry ${entry}), an approximation` : `the viewer's own smooth surface of Protein Data Bank entry ${entry}, from ${size.of}`;
    return `It has the shape of its unit, ${unit.label}: ${whose}. Every protein listed with that unit is drawn the same.`;
  }

  /** The file of shapes, asked for once; asked for again where it could not be read. Resolves to whether it is in. */
  load() {
    return (this.loading ??= loadBeside(SHAPES_FILE)
      .then((pack) => {
        if (pack?.format !== SHAPES_FORMAT) throw new Error(`${SHAPES_FILE} is no file of the units' shapes`);
        this.pack = pack.shapes;
        this.failed = null;
        return true;
      })
      .catch((error) => {
        this.failed = error.message;
        this.loading = null;
        return false;
      }));
  }

  /** A unit's shape, once the file is in: { geometry, reach, data }, or null. Its places are shared by all that wear it, its colours by those coloured alike. */
  shapeFor(unit) {
    const { name } = this.of(unit) || {}, data = this.pack?.[name];
    if (!data) return null;
    if (!this.built.has(name)) this.built.set(name, build(data));
    const own = this.built.get(name), halves = Boolean(unit.form.hetero && data.stands.other);
    if (!own.worn.has(halves)) {
      const geometry = new THREE.BufferGeometry();
      for (const key of ["position", "normal"]) geometry.setAttribute(key, own.attributes[key]);
      geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(own.attributes.position.array.length), 3));
      geometry.setIndex(own.index);
      geometry.boundingBox = own.box;
      geometry.boundingSphere = own.box.getBoundingSphere(new THREE.Sphere());
      const worn = { geometry, surfaces: own.surfaces, halves };
      own.worn.set(halves, worn);
      if (this.colour) colour(worn, this.colour);
    }
    return { geometry: own.worn.get(halves).geometry, surfaces: own.surfaces, halves, reach: data.stands.reach, data };
  }

  /** Every shape coloured by the theme's colour of a protein that a law names. */
  paint(hue) {
    this.colour = new THREE.Color(hue);
    for (const { worn } of this.built.values()) for (const one of worn.values()) colour(one, this.colour);
  }

  dispose() {
    for (const { worn } of this.built.values()) for (const { geometry } of worn.values()) geometry.dispose();
    this.built.clear();
  }
}

/** A shape's places and facings, its surfaces in one, and for each surface which shade of which kind it takes. */
function build(data) {
  const count = data.counts.vertices, position = new Float32Array(3 * count), normal = new Float32Array(3 * count), index = new Uint16Array(3 * data.counts.triangles), surfaces = [];
  let vertex = 0, corner = 0;
  for (const mesh of data.meshes) {
    const first = vertex, { vertices, triangles } = mesh, step = data.unit_nm * NM;
    let x = 0, y = 0, z = 0;
    for (let at = 0; at < vertices.length; at += 3, vertex++) {
      x += position[3 * vertex] = vertices[at] * step;
      y += position[3 * vertex + 1] = vertices[at + 1] * step;
      z += position[3 * vertex + 2] = vertices[at + 2] * step;
    }
    for (let at = 0; at < triangles.length; at++) index[corner++] = first + triangles[at];
    surfaces.push({ first, count: vertex - first, entity: mesh.entity, residues: mesh.residues, upper: y / (vertex - first) > (data.stands.other || Infinity) / 2, turn: Math.atan2(z, x) });
  }
  // Each point faces as the faces round it do, the larger the more.
  for (let at = 0; at < index.length; at += 3) {
    const a = 3 * index[at], b = 3 * index[at + 1], c = 3 * index[at + 2];
    const ux = position[b] - position[a], uy = position[b + 1] - position[a + 1], uz = position[b + 2] - position[a + 2], vx = position[c] - position[a], vy = position[c + 1] - position[a + 1], vz = position[c + 2] - position[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    for (let k = 0; k < 3; k++) {
      const n = 3 * index[at + k];
      normal[n] += x;
      normal[n + 1] += y;
      normal[n + 2] += z;
    }
  }
  for (let n = 0; n < normal.length; n += 3) {
    const long = Math.hypot(normal[n], normal[n + 1], normal[n + 2]) || 1;
    normal[n] /= long;
    normal[n + 1] /= long;
    normal[n + 2] /= long;
  }
  // The largest kind of chain is the unit's own; round the axis its chains take two shades by turns, in each half by itself.
  const own = surfaces.reduce((most, one) => (one.residues > most.residues ? one : most)).entity, rings = new Map();
  for (const one of [...surfaces].sort((a, b) => a.turn - b.turn)) {
    const ring = `${one.entity}${one.upper}`, at = rings.get(ring) || 0;
    rings.set(ring, at + 1);
    one.kind = one.entity === own ? "main" : "beside";
    one.by = at % 2;
  }
  const attributes = { position: new THREE.BufferAttribute(position, 3), normal: new THREE.BufferAttribute(normal, 3) };
  return { attributes, index: new THREE.BufferAttribute(index, 1), surfaces, box: new THREE.Box3().setFromBufferAttribute(attributes.position), worn: new Map() };
}

const WHITE = new THREE.Color(0xffffff), BLACK = new THREE.Color(0x000000), shade = new THREE.Color();

function colour({ geometry, surfaces, halves }, hue) {
  const attribute = geometry.getAttribute("color"), { array } = attribute;
  for (const one of surfaces) {
    const much = SHADES[halves && one.upper ? "second" : one.kind][one.by];
    shade.copy(hue).lerp(much < 0 ? BLACK : WHITE, Math.abs(much));
    for (let n = one.first; n < one.first + one.count; n++) shade.toArray(array, 3 * n);
  }
  attribute.needsUpdate = true;
}
