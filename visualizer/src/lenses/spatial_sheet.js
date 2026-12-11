// A large sheet, as the spatial replay's view draws it (POPULATIONS.md, "A large sheet"; sheet_geometry@1, junctions@1,
// populations@1): a surface whose faces are the members of a population, which an epoch names by `face_population` in
// place of `face_entity_ids` (face f is that population epoch's row f), and junctions that are the rows of populations
// that `join` it (their columns `from` and `to` its members' numbers, or one end a declared entity named on the domain,
// `from_entity_id` or `to_entity_id`; `seam` and `has_seam` a straight seam where two cells share no edge). It is drawn as
// a sheet whose faces are entities is (spatial_surface.js, SurfaceDrawing), and the two give the same picture of one sheet:
//
//   - a face is its member: a press picks `<population>:<number>`, the colour of a quantity of the population is row f's,
//     with nothing looked up for a face, and a face is drawn only while its member is alive (the life rule, livingAt);
//   - a junction whose two ends are cells of the sheet that share an edge, and that states no seam, is a band on that
//     edge (spatial_junctions.js, EdgeJunctions, from the rows here: TableJoins), its two cells found by `from` and `to`
//     among the faces' numbers;
//   - a junction that states a seam is drawn as a seam a shape of kind `segment` states is (spatial_segment.js): a rod
//     from one place to the other (SeamRods), in the frame of the sheet whose cells it joins (the surface's own frame),
//     in the finish its population's `seam_origin` states (an illustration's where its kind is `illustrative`, else what
//     the run records: spatial_surface.js, seamsOf);
//   - a junction with an end that is a declared entity (a bath, a node) and no seam is drawn as an explicit junction with
//     an end that has no shape is: not at all; it is listed and chosen, and its panel names that entity, a press away.
//
// Nothing is made for a face or a junction: each epoch's bands and seams are typed arrays, made once, written in place.

import * as T from "../three.js";
import { edgeTwins } from "./spatial_edges.js";
import { levelFor } from "./spatial_forms.js";
import { ringSpacing } from "./spatial_finish.js";
import { entityId } from "./spatial_ids.js";
import { memberId } from "../spatial/contract.js";
import { livingAt, livesChange, rowOf } from "./spatial_population.js";
import { ROD, seamSize, seamTurn } from "./spatial_segment.js";

/** Whether an epoch of a surface says whose its faces are: declared entities (`face_entity_ids`) or a population's members (`face_population`). */
export const facesNamed = (epoch) => Array.isArray(epoch?.face_entity_ids) || Boolean(epoch?.face_population);

/** The populations whose members a surface's faces are, in any epoch (a domain's declaration): a Set of their ids. */
export const facePopulationsOf = (domain) => new Set((domain?.epochs ?? []).map((epoch) => epoch?.face_population?.domain_id).filter((id) => typeof id === "string"));

/** The populations of junctions of a run that join one of `populations` (ids): the reader's, in the run's order. */
export const joiningOf = (run, populations) => [...(run.populations?.values() ?? [])].filter((population) => population.joins && populations.has(population.joins));

/**
 * Whether a population of junctions can have a row drawn: both of its ends are columns (a band on its cells' edge), or an
 * epoch of it gives seams. One with a constant end and no seam is drawn nowhere, and a quantity of it colours nothing.
 */
export const drawsAny = (population) => (!population.fromEntity && !population.toEntity) || (population.checked?.data?.epochs ?? []).some((epoch) => Boolean(epoch?.arrays?.seam));

/** The surface shapes of a run whose faces are the members of the population `populationId` in some epoch: a large sheet's cells are drawn as its faces. */
export const sheetsOfPopulation = (run, populationId) => [...run.shapes.values()].filter((shape) => shape.kind === "surface" && facePopulationsOf((run.view?.domains ?? []).find((domain) => domain.domain_id === shape.domain_id)).has(populationId));

/** Whether the faces of two members of a large sheet's cells (by their numbers) share an edge in the epoch `found` (the reader's surface). */
export function shareEdge(found, a, b) {
  const numbers = found?.faceNumbers, fa = numbers ? rowOf(numbers, a) : -1, fb = numbers ? rowOf(numbers, b) : -1;
  if (fa < 0 || fb < 0) return false;
  const { twin, face } = edgeTwins(found.faceOffsets, found.faceVertices);
  for (let c = found.faceOffsets[fa]; c < found.faceOffsets[fa + 1]; c += 1) if (twin[c] >= 0 && face[twin[c]] === fb) return true;
  return false;
}

/**
 * The junctions of a cell of a large sheet at a time, on a side (a member `number` of the population the junctions join):
 * [{ population, id, first, other }] for each row of each population of junctions that joins it (joiningOf) whose `from`
 * or `to` is its number: the junction's member id, whether the cell is its first end, and the id of its other end (a
 * member's, or the declared entity named on the domain). Read from the tables in force, a pass over their typed columns;
 * made where a cell's panel asks.
 */
export function junctionsOf(run, population, number, time, side) {
  const out = [];
  for (const { population: joining, table } of joinTables(run, joiningOf(run, new Set([population.id])), time, side) ?? []) {
    for (let row = 0; row < table.count; row += 1) {
      const from = table.from ? table.from[row] : null, to = table.to ? table.to[row] : null;
      if (from !== number && to !== number) continue;
      const first = from === number;
      const other = first ? (to === null ? joining.toEntity : memberId(population.id, to)) : from === null ? joining.fromEntity : memberId(population.id, from);
      out.push({ population: joining, id: memberId(joining.id, table.numbers[row]), first, other });
    }
  }
  return out;
}

/** Face f's id on the page: the declared entity it is (`face_entity_ids`), or its member's id (`face_population`), or null. Made where one is asked for. */
export function faceIdOf(found, f) {
  if (found?.faceEntityIds) return found.faceEntityIds[f] ?? null;
  if (found?.faceNumbers && found.facePopulation && f >= 0 && f < found.faceNumbers.length) return memberId(found.facePopulation.population, found.faceNumbers[f]);
  return null;
}

/**
 * The table of the population a surface's epoch names for its faces (found.facePopulation), read once for the epoch's
 * mesh: what RunView.population gives at a time within the epoch, with `changes`, whether any of its rows is born or
 * retired within the run (where none is, every face is alive throughout the epoch, and no face's life is asked again);
 * or null where it cannot be read as the epoch the surface names.
 */
export function faceTable(run, found, time, side) {
  const table = run.population(found.facePopulation.population, time, side);
  return table.status === "read" && table.epoch === found.facePopulation.epoch && table.count === found.faceCount ? { table, changes: livesChange(table) } : null;
}

/**
 * Each face's life at a time, on a side, for a surface whose faces are members: into `out`, 1 for each face whose member
 * is alive then by the life rule (livingAt, row f of `held.table`, faceTable) and 0 for each that is not. Where the
 * population's epoch in force then is not the one the surface names (a package the whole check refuses), or its table
 * cannot be read, no face is alive. Returns whether every face is alive. Nothing is made.
 */
export function faceLives(run, found, held, time, side, out) {
  if (!held || run.epoch(found.facePopulation.population, time, side)?.epoch_id !== found.facePopulation.epoch) {
    out.fill(0);
    return false;
  }
  if (!held.changes) return true;
  let all = true;
  for (let f = 0; f < out.length; f += 1) {
    const alive = livingAt(held.table, f, time, side) ? 1 : 0;
    out[f] = alive;
    if (!alive) all = false;
  }
  return all;
}

/**
 * The junctions of a large sheet at a time: the rows of the tables in force of the populations that join its cells
 * (joiningOf), each a junction, in the populations' order and each table's own. `tables` is [{ population, table }] (the
 * reader's population and what RunView.population gives). Each junction k: its population's place in `tables` (`popOf`),
 * its row (`rowAt`); whether its life spans the whole run (`always`). Typed, made once for the tables.
 */
export class TableJoins {
  constructor(tables) {
    this.tables = tables;
    const count = tables.reduce((sum, { table }) => sum + table.count, 0);
    this.count = count;
    this.popOf = new Uint16Array(count);
    this.rowAt = new Uint32Array(count);
    this.always = new Uint8Array(count);
    let k = 0;
    tables.forEach(({ table }, p) => {
      for (let row = 0; row < table.count; row += 1, k += 1) {
        this.popOf[k] = p;
        this.rowAt[k] = row;
        this.always[k] = (table.born && table.born[row]) || (table.retired && table.retired[row]) ? 0 : 1;
      }
    });
    this.key = tables.map(({ population, table }) => `${population.id}@${table.epoch}`).join(",");
  }

  /** Whether junction k is alive at a time, on a side: its row by the life rule. */
  holds(k, time, side) {
    return livingAt(this.tables[this.popOf[k]].table, this.rowAt[k], time, side);
  }

  /** Junction k's member id (`joins:4`), made where one is asked for. */
  idOf(k) {
    const { population, table } = this.tables[this.popOf[k]];
    return memberId(population.id, table.numbers[this.rowAt[k]]);
  }

  /**
   * The bands of an epoch of the sheet (`found`, the reader's surface, whose faces are members): for each junction whose
   * two ends are columns, of the population the faces are, both faces of the epoch, that states no seam, one band for each
   * edge their two faces share (the corner of its first end's face whose edge the second's has too, edgeTwins). Written
   * into `into` (an EdgeJunctions): `count`, and for each band `joinOf` (its junction), `from` and `to` (its edge's two
   * vertices), `fa` and `fb` (its first end's face and its second's). Two passes over typed columns: nothing is made for a band.
   */
  bands(found, into) {
    const numbers = found.faceNumbers, { twin, face, next } = edgeTwins(found.faceOffsets, found.faceVertices), offsets = found.faceOffsets;
    const visit = (write) => {
      let n = 0;
      for (let k = 0; k < this.count; k += 1) {
        const { population, table } = this.tables[this.popOf[k]], row = this.rowAt[k];
        if (!numbers || !table.from || !table.to || population.joins !== found.facePopulation?.population || (table.has_seam && table.has_seam[row])) continue;
        const fa = rowOf(numbers, table.from[row]), fb = rowOf(numbers, table.to[row]);
        if (fa < 0 || fb < 0) continue;
        for (let c = offsets[fa]; c < offsets[fa + 1]; c += 1) {
          if (twin[c] < 0 || face[twin[c]] !== fb) continue;
          if (write) {
            into.joinOf[n] = k;
            into.from[n] = found.faceVertices[c];
            into.to[n] = next[c];
            into.fa[n] = fa;
            into.fb[n] = fb;
          }
          n += 1;
        }
      }
      return n;
    };
    const count = visit(false);
    into.count = count;
    for (const name of ["joinOf", "from", "to", "fa", "fb"]) into[name] = new Uint32Array(count);
    visit(true);
  }

  /**
   * Each junction's place in the row of a quantity that colours them (RunView.entitiesAt of `track`): its row, where the
   * track is of its population and the row read is of its table's epoch; -1 for every other. Into `out` (Int32Array of count).
   */
  slotsFor(track, found, out) {
    for (let k = 0; k < this.count; k += 1) {
      const { population, table } = this.tables[this.popOf[k]];
      out[k] = track?.population === population && found?.epoch === table.epoch ? this.rowAt[k] : -1;
    }
    return out;
  }
}

/** The tables in force at a time, on a side, of the populations of junctions `populations`: [{ population, table }], or undefined while one is not read. */
export function joinTables(run, populations, time, side) {
  const out = [];
  for (const population of populations) {
    const table = run.population(population.id, time, side);
    if (table.status === "loading") return undefined;
    if (table.status === "read") out.push({ population, table });
  }
  return out;
}

/**
 * The seams the rows of a large sheet's junctions state (`seam`, where `has_seam` is 1), each drawn as a segment's seam
 * is (spatial_segment.js; spatial_kinds.js, SegmentKind): a rod from its first place to its second, in the frame of the
 * sheet, and a dart at its middle where a quantity that is directed colours it. Its rods are one instanced mesh of the
 * scene's unit cylinder at the level the scene's own forms take for a segment (levelFor the rod's thickness on the
 * screen), in the scene's material for its finish, and its darts another, in the ink's; each instance's look as the
 * scene gives a segment's (its rings' spacing the rod's). `junctions` is a TableJoins; the rods are written in place at
 * each placing: nothing is made for a seam.
 */
export class SeamRods {
  /** The seams of the junctions of one population, the `p`-th of `junctions` (a TableJoins): each population's are a mesh of their own, coloured or faint as a quantity of it is. */
  constructor(junctions, p) {
    this.junctions = junctions;
    this.population = junctions.tables[p].population;
    let count = 0;
    for (let k = 0; k < junctions.count; k += 1) if (junctions.popOf[k] === p && this.seamOf(k)) count += 1;
    this.count = count;
    this.joinOf = new Uint32Array(count);
    this.ends = new Float64Array(count * 6);
    let n = 0;
    for (let k = 0; k < junctions.count; k += 1) {
      if (junctions.popOf[k] !== p || !this.seamOf(k)) continue;
      const { table } = junctions.tables[junctions.popOf[k]], row = junctions.rowAt[k];
      this.joinOf[n] = k;
      this.ends.set(table.seam.subarray(6 * row, 6 * row + 6), 6 * n);
      n += 1;
    }
    this.a = [0, 0, 0];
    this.b = [0, 0, 0];
    this.alive = new Uint8Array(count).fill(1);
    this.rods = this.darts = null;
    this.level = 1;
  }

  /** Whether junction k states a seam. */
  seamOf(k) {
    const { table } = this.junctions.tables[this.junctions.popOf[k]], row = this.junctions.rowAt[k];
    return Boolean(table.seam && table.has_seam && table.has_seam[row]);
  }

  /**
   * Its two meshes in a scene, added to the scene's group as a shape's forms are: the rods in `finish` (the picture's
   * finish for what the run records, or faint glass where another quantity colours the picture), and, where `way` is not
   * 0 (a quantity that is directed colours them), the darts in the ink's, pointing the way it counts positive.
   */
  make(scene, finish, way, pick) {
    this.way = way;
    this.finish = finish;
    this.rodLook = this.look(this.count, ringSpacing(ROD));
    this.rods = this.instanced(scene, "cylinder", finish, this.rodLook, pick);
    this.rods.castShadow = finish !== "faded";
    this.rods.receiveShadow = finish !== "faded";
    if (way) {
      this.dartLook = this.look(this.count, ringSpacing(ROD));
      this.darts = this.instanced(scene, "dart", "ink", this.dartLook, pick);
      this.darts.receiveShadow = true;
    }
    this.scene = scene;
  }

  look(count, spacing) {
    const look = new T.InstancedBufferAttribute(new Float32Array(Math.max(1, count) * 4), 4).setUsage(T.DynamicDrawUsage);
    for (let k = 0; k < Math.max(1, count); k += 1) look.setXYZW(k, 0, 1, 0, spacing);
    return look;
  }

  instanced(scene, unit, finish, look, pick) {
    const mesh = new T.InstancedMesh(this.geometry(scene, unit, look), scene.material(finish, false, true), Math.max(1, this.count));
    mesh.count = this.count;
    mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
    mesh.frustumCulled = false;
    mesh.setColorAt(0, new T.Color(1, 1, 1));
    mesh.instanceColor.setUsage(T.DynamicDrawUsage);
    mesh.userData.unit = unit;
    mesh.userData.pick = (hit) => (hit.instanceId == null || hit.instanceId >= this.count ? null : pick(this.joinOf[hit.instanceId]));
    scene.group.add(mesh);
    return mesh;
  }

  /** A unit form's geometry at the seams' level, the scene's own, with this mesh's looks beside it. */
  geometry(scene, unit, look) {
    const form = scene.unit(unit, this.level), geometry = new T.BufferGeometry();
    if (form.index) geometry.setIndex(form.index);
    for (const [name, attribute] of Object.entries(form.attributes)) geometry.setAttribute(name, attribute);
    geometry.setAttribute("aSpLook", look);
    geometry.boundingSphere = form.boundingSphere;
    return geometry;
  }

  /** The level a segment's rod takes at `pixels` to the picture's unit, as the scene's forms do (the darts are flat: one level). */
  setView(pixels) {
    if (!this.rods) return false;
    const level = levelFor(ROD * pixels);
    if (level === this.level) return false;
    this.level = level;
    const old = this.rods.geometry;
    this.rods.geometry = this.geometry(this.scene, "cylinder", this.rodLook);
    old.dispose();
    return true;
  }

  /** Which seams are alive at a time, on a side: each its junction's row by the life rule. Nothing is made. */
  live(time, side) {
    for (let n = 0; n < this.count; n += 1) {
      const k = this.joinOf[n];
      this.alive[n] = this.junctions.always[k] || this.junctions.holds(k, time, side) ? 1 : 0;
    }
  }

  /** Place every rod and dart in `frame` (the sheet's frame at the time read), about `origin`: one not alive then (live) is not drawn. */
  place(scene, frame, origin) {
    const m = this.rods.instanceMatrix.array, d = this.darts?.instanceMatrix.array ?? null, { a, b, ends } = this;
    for (let n = 0; n < this.count; n += 1) {
      const at = n * 16;
      if (!this.alive[n]) {
        m.fill(0, at, at + 16);
        if (d) d.fill(0, at, at + 16);
        continue;
      }
      for (let c = 0; c < 3; c += 1) {
        a[c] = ends[6 * n + c];
        b[c] = ends[6 * n + 3 + c];
      }
      seamTurn(frame, a, b, origin, scene.scale, scene.position, scene.turn, scene.along, scene.align);
      seamSize(false, Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) * scene.scale, scene.size);
      scene.matrix.compose(scene.position, scene.turn, scene.size);
      scene.matrix.toArray(m, at);
      if (!d) continue;
      if (this.way < 0) scene.turn.multiply(scene.flip);
      seamSize(true, 0, scene.size);
      scene.matrix.compose(scene.position, scene.turn, scene.size);
      scene.matrix.toArray(d, at);
    }
    this.rods.instanceMatrix.needsUpdate = true;
    if (this.darts) this.darts.instanceMatrix.needsUpdate = true;
  }

  /** Every rod in `tone` (the finish's, where nothing colours it by value), and every dart in the ink's `way` tone. */
  tint(tone, way) {
    if (!this.rods) return;
    for (let n = 0; n < this.count; n += 1) this.rods.setColorAt(n, tone);
    this.rods.instanceColor.needsUpdate = true;
    if (!this.darts) return;
    for (let n = 0; n < this.count; n += 1) this.darts.setColorAt(n, way);
    this.darts.instanceColor.needsUpdate = true;
  }

  /**
   * Colour each rod by its junction's value of the quantity that colours them, from `found` (its row, every member's at
   * once, typed) at each junction's place (`slots`, TableJoins.slotsFor); one with no value in the look of no value.
   */
  paint(found, slots, { scale, memberAt }, blankColour, colour) {
    const values = found?.values ?? null, valid = found?.valid, width = found?.width, rgb = this.rgb ?? (this.rgb = [0, 0, 0]);
    let looked = false;
    for (let n = 0; n < this.count; n += 1) {
      const k = slots[this.joinOf[n]], ok = values !== null && k >= 0 && valid[k] !== 0 && scale.at(values[k * width + memberAt], rgb) !== null;
      if (ok) colour.setRGB(rgb[0], rgb[1], rgb[2], T.SRGBColorSpace);
      this.rods.setColorAt(n, ok ? colour : blankColour);
      const blank = ok ? 0 : 1;
      if (this.rodLook.getZ(n) !== blank) {
        this.rodLook.setZ(n, blank);
        looked = true;
      }
    }
    this.rods.instanceColor.needsUpdate = true;
    if (looked) this.rodLook.needsUpdate = true;
  }

  /** Shown or not, with its sheet. */
  show(shown) {
    if (this.rods) this.rods.visible = shown;
    if (this.darts) this.darts.visible = shown;
  }

  dispose() {
    for (const mesh of [this.rods, this.darts]) {
      if (!mesh) continue;
      mesh.removeFromParent();
      mesh.geometry.dispose();
      mesh.dispose();
    }
  }
}

/** The page's id of junction k of a run (TableJoins), for a press. */
export const junctionPick = (run, junctions) => (k) => entityId(run.id, junctions.idOf(k));
