// The junctions of a sheet of cells, as the spatial replay's view draws them on the edges their cells share (junctions@1;
// docs/spatial_replay_v2/SURFACES.md, "A junction's seam"). A junction is an entity of its own whose two relationships
// name its first end and its second (RunView.junctions, `from` and `to`).
//
//   - Where a junction's two ends are cells of one sheet that share an edge in the epoch shown, and it has no shape of its
//     own, the picture draws it on that edge (EdgeJunctions): a band along the edge, standing through the sheet and a
//     little proud of it, above its top and below its bottom (a slab's) or on both of its sides (a skin's). It is wider
//     than the seam's line and lit as a solid, so that it is told from the plain seam between two cells; it stops short
//     of the edge's two ends, so that the bands meeting at a corner stay apart. Its form is the picture's own; where it
//     stands is the run's. A junction whose cells share no edge is drawn by the segment the run states
//     (spatial_kinds.js, SegmentKind), and one with an end that has no shape is not drawn (it is listed, and chosen there).
//   - Coloured by a quantity of junctions, each band takes its junction's value. A quantity that is `directed` puts a
//     mark of its way on each band, pointing across its edge the way the quantity counts positive: from the junction's
//     first end to its second, for a flow (from_to) and for the second end's value less the first's (to_minus_from), and
//     back for the first's less the second's (from_minus_to). It is a dart, a flat arrowhead notched at its back
//     (spatial_forms.js), lying on the band's top and under its bottom, so that it is read from either side of the sheet
//     and from any angle the sheet can be seen at; small against its band (BAND.dart of a cell, a band and a half) and flat,
//     so that the band's colour stays what the eye reads first; in a tone of its own that no value changes; of one size.
//   - One epoch's bands are two instanced meshes, its bands and its darts, made the first time the epoch is shown, written
//     once where the sheet stands still and again at each time where it moves, from its vertices, in one loop over typed
//     arrays: nothing is made for a band at a time.
//   - A large sheet's junctions are the rows of populations that join its cells (spatial_sheet.js, TableJoins): their
//     bands are found from the rows' `from` and `to` among the faces' numbers, typed, and drawn as these are.
//
// The sizes are the picture's own, in the sheet's cells' size (sheetSize): a band BAND.width wide and BAND.rise proud, its
// dart BAND.dart long and as wide, BAND.lift above the band's top and below its bottom.

import * as T from "../three.js";
import { edgeTwins, faceNormal, facePlaces } from "./spatial_edges.js";
import { ringSpacing } from "./spatial_finish.js";
import { entityId } from "./spatial_ids.js";

/**
 * A band's width, how far it stands proud of the sheet, and how far short of each end of its edge it stops; its dart's
 * length across the edge (and its width along it), and how far above the band's top it lies: in the size of the sheet's cells.
 */
export const BAND = Object.freeze({ width: 1 / 14, rise: 1 / 28, short: 1 / 28, dart: 1 / 9, lift: 1 / 160 });

/** The sign of a quantity's arrow along a junction: +1 from its first end to its second, -1 back, 0 for a quantity with no direction. */
export const wayOf = (track) => (!track?.directed ? 0 : track.directed === "from_minus_to" ? -1 : 1);

const INDEX = new WeakMap(); // a run -> { ends, shaped }

/**
 * A run's junctions by their ends, found once: `ends` maps each entity to the junctions it is an end of ({ junction,
 * other }: the junction, and the entity at its other end), and `shaped` holds the junctions that have a shape of their own.
 */
export function junctionIndex(run) {
  let held = INDEX.get(run);
  if (!held) {
    const ends = new Map(), shaped = new Set([...(run.shapes?.values() ?? [])].map((shape) => shape.entity_id));
    for (const junction of run.junctions?.values() ?? []) {
      for (const [end, other] of [[junction.from, junction.to], [junction.to, junction.from]]) {
        if (!ends.has(end)) ends.set(end, []);
        ends.get(end).push({ junction, other });
      }
    }
    INDEX.set(run, (held = { ends, shaped }));
  }
  return held;
}

/** The junctions a sheet draws on its edges: those whose two ends are both among its face entities, and that have no shape of their own. */
export function sheetJoins(run, faceEntities) {
  const { shaped } = junctionIndex(run);
  return [...(run.junctions?.values() ?? [])].filter((junction) => faceEntities.has(junction.from) && faceEntities.has(junction.to) && !shaped.has(junction.id));
}

/**
 * The edges of an epoch a junction's two cells share: the corner of its first end's face whose edge the second end's
 * face has too (edgeTwins), for each such edge; none where either end is no face of the epoch or they share no edge.
 */
export function sharedEdges(found, junction) {
  if (!found.faceEntityIds) return [];
  const places = facePlaces(found.faceEntityIds), fa = places.get(junction.from), fb = places.get(junction.to);
  if (fa === undefined || fb === undefined) return [];
  const { twin, face } = edgeTwins(found.faceOffsets, found.faceVertices), out = [];
  for (let c = found.faceOffsets[fa]; c < found.faceOffsets[fa + 1]; c += 1) if (twin[c] >= 0 && face[twin[c]] === fb) out.push(c);
  return out;
}

/** Whether a junction holds at a time: within one of its relationships' intervals (a null end is the run's end). */
function holds(junction, time) {
  for (const span of junction.intervals) if (span.start_s <= time && (span.end_s === null || time < span.end_s)) return true;
  return false;
}

/**
 * One epoch's junctions drawn on its edges: `found` the surface when the epoch is first shown (the reader's), `joins` the
 * sheet's junctions drawn on edges (sheetJoins), `mesh` the epoch's mesh (its middle and scale, and a slab's depth), `slab`
 * whether it is one, and { run, size (the cells' size, in the run's unit), way (wayOf the quantity that colours them, 0
 * for none), band, arrow (the materials), units ({ box, dart }: the unit forms) }. Its `group` holds its two meshes, and
 * is the drawing's to show.
 */
export class EdgeJunctions {
  /**
   * `joins` is the sheet's junctions drawn on edges: the declared junctions (sheetJoins), or, for a large sheet whose
   * junctions are the rows of populations, those rows (spatial_sheet.js, TableJoins), whose `bands` finds each band's edge
   * from its `from` and `to` among the faces' numbers. A band's junction is then its place among the rows (`rows`), and
   * `joins` is null.
   */
  constructor(found, joins, { mesh, slab, run, size, way, band, arrow, units }) {
    this.run = run;
    this.rows = Array.isArray(joins) ? null : joins;
    this.joins = this.rows ? null : joins;
    this.mesh = mesh;
    this.way = way;
    if (this.rows) this.rows.bands(found, this);
    else {
      const edges = joins.map((junction) => sharedEdges(found, junction)), count = edges.reduce((sum, list) => sum + list.length, 0);
      this.count = count;
      // Each band: its junction (its place in `joins`), the two vertices of its edge, and the faces of its first end and its second.
      this.joinOf = new Uint32Array(count);
      this.from = new Uint32Array(count);
      this.to = new Uint32Array(count);
      this.fa = new Uint32Array(count);
      this.fb = new Uint32Array(count);
      const { twin, face, next } = edgeTwins(found.faceOffsets, found.faceVertices);
      let n = 0;
      edges.forEach((list, k) => {
        for (const c of list) {
          this.joinOf[n] = k;
          this.from[n] = found.faceVertices[c];
          this.to[n] = next[c];
          this.fa[n] = face[c];
          this.fb[n] = face[twin[c]];
          n += 1;
        }
      });
    }
    // Whether each junction holds throughout the run, its life and its intervals (a row's, its life alone): only those that
    // do not are asked at each time.
    this.always = this.rows
      ? this.rows.always
      : Uint8Array.from(joins, (junction) => {
          const life = run.entities?.get(junction.id)?.lifetime;
          return (!life || (life.birth_s === null && life.death_s === null)) && junction.intervals.some((span) => span.start_s <= run.start && span.end_s === null) ? 1 : 0;
        });
    this.fixed = this.always.every((flag) => flag === 1); // on a sheet that stands still, placed once
    // Its sizes in the picture.
    const scale = mesh.scale, s = size * scale;
    this.width = BAND.width * s;
    this.rise = BAND.rise * s;
    this.short = BAND.short * s;
    this.dart = BAND.dart * s;
    this.lift = BAND.lift * s;
    this.flat = slab; // a slab's top faces its frame's +z, and it stands `depth` deep
    this.depth = slab ? mesh.depth : 0;
    this.group = new T.Group();
    this.group.visible = false;
    this.bands = this.instanced(units.box, band, ringSpacing(this.width / 2));
    this.bands.castShadow = this.bands.receiveShadow = band.userData.finish !== "faded"; // glass casts no shadow
    this.group.add(this.bands);
    this.arrows = null;
    if (way) {
      this.arrows = this.instanced(units.dart, arrow, ringSpacing(this.dart));
      this.arrows.receiveShadow = true;
      this.group.add(this.arrows);
    }
    this.centroid = new Float64Array(3);
    this.normal = [0, 0, 0];
    this.slots = null; // each junction's place among the entities of the quantity that colours them, found once
  }

  /** An instanced mesh of a unit form for each band, in a material, with each instance's look (no value, its rings' spacing). */
  instanced(unit, material, spacing) {
    const geometry = new T.BufferGeometry(), count = Math.max(1, this.count);
    if (unit.index) geometry.setIndex(unit.index);
    for (const [name, attribute] of Object.entries(unit.attributes)) geometry.setAttribute(name, attribute);
    const look = new Float32Array(count * 4);
    for (let k = 0; k < count; k += 1) {
      look[k * 4 + 1] = 1;
      look[k * 4 + 3] = spacing;
    }
    geometry.setAttribute("aSpLook", new T.InstancedBufferAttribute(look, 4).setUsage(T.DynamicDrawUsage));
    geometry.boundingSphere = unit.boundingSphere;
    const mesh = new T.InstancedMesh(geometry, material, count);
    mesh.count = this.count;
    mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
    mesh.setColorAt(0, new T.Color(1, 1, 1)); // its colours' buffer, written in place from then on
    mesh.instanceColor.setUsage(T.DynamicDrawUsage);
    mesh.frustumCulled = false;
    mesh.userData.pick = (hit) => (hit.instanceId == null || hit.instanceId >= this.count ? null : entityId(this.run.id, this.idOf(this.joinOf[hit.instanceId])));
    return mesh;
  }

  /** Junction k's id: a declared junction's, or a row's member id (`joins:4`), made where one is asked for. */
  idOf(k) {
    return this.rows ? this.rows.idOf(k) : this.joins[k].id;
  }

  /** Whether junction k, which does not hold throughout the run, holds and is alive at a time. */
  holdsAt(k, time, side) {
    return this.rows ? this.rows.holds(k, time, side) : holds(this.joins[k], time) && this.run.alive(this.joins[k].id, time, side);
  }

  /**
   * Place every band at a time, from the vertices of the surface then (`found`, the reader's): about the epoch's middle at
   * the picture's scale, as its mesh's corners are. A band whose edge has a vertex not given, or whose junction does not
   * hold or is not alive at the time, is not drawn (its matrix is nought). One loop; nothing is made.
   */
  place(found, time, side) {
    const { vertices, valid, faceOffsets, faceVertices } = found, { centre, scale } = this.mesh, m = this.bands.instanceMatrix.array, a = this.arrows?.instanceMatrix.array ?? null;
    const W = this.width, R = this.rise, low = -this.depth - R, high = R, H = high - low, zc = (high + low) / 2, way = this.way, D = this.dart * way, Hd = H + 2 * this.lift;
    const cx = centre[0], cy = centre[1], cz = centre[2], c = this.centroid, n = this.normal;
    for (let j = 0; j < this.count; j += 1) {
      const k = this.joinOf[j], u = this.from[j] * 3, v = this.to[j] * 3, at = j * 16;
      if ((valid && (valid[this.from[j]] === 0 || valid[this.to[j]] === 0)) || (!this.always[k] && !this.holdsAt(k, time, side))) {
        m.fill(0, at, at + 16);
        if (a) a.fill(0, at, at + 16);
        continue;
      }
      const ux = (vertices[u] - cx) * scale, uy = (vertices[u + 1] - cy) * scale, uz = (vertices[u + 2] - cz) * scale;
      let ex = (vertices[v] - cx) * scale - ux, ey = (vertices[v + 1] - cy) * scale - uy, ez = (vertices[v + 2] - cz) * scale - uz;
      const L = Math.hypot(ex, ey, ez) || 1, mx = ux + ex / 2, my = uy + ey / 2, mz = uz + ez / 2;
      ex /= L;
      ey /= L;
      ez /= L;
      // Its up: a slab's +z; a skin's, the mean of its two faces' normals, the second turned to the first's side.
      let px = 0, py = 0, pz = 1;
      if (!this.flat) {
        faceNormal(faceOffsets, faceVertices, vertices, this.fa[j], n);
        const nx = n[0], ny = n[1], nz = n[2];
        faceNormal(faceOffsets, faceVertices, vertices, this.fb[j], n);
        const s = nx * n[0] + ny * n[1] + nz * n[2] < 0 ? -1 : 1, size = Math.hypot(nx + s * n[0], ny + s * n[1], nz + s * n[2]);
        if (size > 0) {
          px = (nx + s * n[0]) / size;
          py = (ny + s * n[1]) / size;
          pz = (nz + s * n[2]) / size;
        }
      }
      // Across the edge, in the sheet: towards the second end's face (from the edge's middle to that face's middle).
      let qx = py * ez - pz * ey, qy = pz * ex - px * ez, qz = px * ey - py * ex;
      const q = Math.hypot(qx, qy, qz) || 1;
      qx /= q;
      qy /= q;
      qz /= q;
      this.middleOf(found, this.fb[j], c);
      if (qx * ((c[0] - cx) * scale - mx) + qy * ((c[1] - cy) * scale - my) + qz * ((c[2] - cz) * scale - mz) < 0) {
        qx = -qx;
        qy = -qy;
        qz = -qz;
      }
      // The band: a unit box across (x), along (y) and up (z), short of its edge's ends. Along is up x across, the edge's
      // own way or its reverse, so that the box is never mirrored (a first end's cell listed clockwise on a slab, whose up
      // is the frame's +z, would make across x along point down): its faces then face out.
      const Lb = Math.max(L - 2 * this.short, L / 2);
      m[at] = qx * W;
      m[at + 1] = qy * W;
      m[at + 2] = qz * W;
      m[at + 3] = 0;
      m[at + 4] = (py * qz - pz * qy) * Lb;
      m[at + 5] = (pz * qx - px * qz) * Lb;
      m[at + 6] = (px * qy - py * qx) * Lb;
      m[at + 7] = 0;
      m[at + 8] = px * H;
      m[at + 9] = py * H;
      m[at + 10] = pz * H;
      m[at + 11] = 0;
      m[at + 12] = mx + px * zc;
      m[at + 13] = my + py * zc;
      m[at + 14] = mz + pz * zc;
      m[at + 15] = 1;
      if (!a) continue;
      // The dart: its plates on the band's top and under its bottom (BAND.lift beyond each), about the band's middle,
      // across its edge, its tip the way the quantity counts positive; its width along the edge, across x up (one way of
      // the edge or the other), so that its frame is never mirrored and its plates face out; turned end for end, not
      // mirrored, for the other way.
      a[at] = (qy * pz - qz * py) * D;
      a[at + 1] = (qz * px - qx * pz) * D;
      a[at + 2] = (qx * py - qy * px) * D;
      a[at + 3] = 0;
      a[at + 4] = qx * D;
      a[at + 5] = qy * D;
      a[at + 6] = qz * D;
      a[at + 7] = 0;
      a[at + 8] = px * Hd;
      a[at + 9] = py * Hd;
      a[at + 10] = pz * Hd;
      a[at + 11] = 0;
      a[at + 12] = mx + px * zc;
      a[at + 13] = my + py * zc;
      a[at + 14] = mz + pz * zc;
      a[at + 15] = 1;
    }
    this.bands.instanceMatrix.needsUpdate = true;
    this.bands.boundingSphere = null; // its instances moved: a press is tested against where they are now
    if (this.arrows) {
      this.arrows.instanceMatrix.needsUpdate = true;
      this.arrows.boundingSphere = null;
    }
  }

  /** The middle of a face's vertices, in the surface's frame, into `out`. */
  middleOf({ vertices, faceOffsets, faceVertices }, f, out) {
    const start = faceOffsets[f], end = faceOffsets[f + 1];
    out[0] = out[1] = out[2] = 0;
    for (let c = start; c < end; c += 1) {
      const p = faceVertices[c] * 3;
      out[0] += vertices[p];
      out[1] += vertices[p + 1];
      out[2] += vertices[p + 2];
    }
    out[0] /= end - start;
    out[1] /= end - start;
    out[2] /= end - start;
  }

  /**
   * Colour each band by its junction's value of the quantity that colours them, at the time: from `found`, every
   * junction's at once, typed (RunView.entitiesAt, as the scene read it once for the time), each band's from its junction's
   * place in the quantity's list (found once) and the member's (`memberAt`). A band with no value is drawn in the look of
   * no value. The arrows keep their own tone.
   */
  paint(found, { track, scale, memberAt }) {
    if (this.rows) this.slots = this.rows.slotsFor(track, found, this.slots ?? new Int32Array(this.rows.count)); // a row's place, where the row read is of its table's epoch
    else if (!this.slots) {
      const places = new Map((track.entities ?? []).map((id, k) => [id, k]));
      this.slots = Int32Array.from(this.joins, (junction) => places.get(junction.id) ?? -1);
    }
    const values = found?.values ?? null, valid = found?.valid, width = found?.width;
    const colour = this.bands.instanceColor.array, look = this.bands.geometry.attributes.aSpLook;
    let changed = false;
    for (let j = 0; j < this.count; j += 1) {
      const k = this.slots[this.joinOf[j]];
      const blank = values !== null && k >= 0 && valid[k] !== 0 && scale.linear(values[k * width + memberAt], colour, j * 3) ? 0 : 1;
      if (look.array[j * 4 + 2] !== blank) {
        look.array[j * 4 + 2] = blank;
        changed = true;
      }
    }
    this.bands.instanceColor.needsUpdate = true;
    if (changed) look.needsUpdate = true;
  }

  /** The bands' tone where nothing colours them by value, and the arrows' own. */
  tint(band, arrow) {
    for (let j = 0; j < this.count; j += 1) band.toArray(this.bands.instanceColor.array, j * 3);
    this.bands.instanceColor.needsUpdate = true;
    if (!this.arrows) return;
    for (let j = 0; j < this.count; j += 1) arrow.toArray(this.arrows.instanceColor.array, j * 3);
    this.arrows.instanceColor.needsUpdate = true;
  }

  dispose() {
    this.bands.geometry.dispose();
    this.bands.dispose();
    this.arrows?.geometry.dispose();
    this.arrows?.dispose();
  }
}
