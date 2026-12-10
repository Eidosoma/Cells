// A surface of the spatial replay's view (sheet_geometry@1, surface_quantity@1; docs/spatial_replay_v2/SURFACES.md, "How
// it is drawn"): the drawing of a shape of the kind surface (src/lenses/spatial_kinds.js, SurfaceKind), made anew at
// each time from what the reader gives (src/spatial/package.js, RunView.surface).
//
//   - Each face is a flat polygon between its recorded vertices. It is cut into triangles for drawing only, in its own
//     plane, by ear cutting (three.js's ShapeUtils), once for each epoch: what joins what is fixed within an epoch. Both
//     of its sides are drawn, and it is shaded flat: its material is double-sided and flat-shaded, so that the light
//     on it is that of its own plane, from either side.
//   - An epoch's mesh (EpochMesh) is built the first time the epoch is shown, kept, and disposed of with the scene. Its
//     buffers are sized once: a corner of each face is one vertex of the mesh, so that a face can carry one colour of
//     its own. Its places are held in the surface's frame, about the epoch's own middle; the frame's place at the time
//     and the picture's origin are the mesh's own transform. A surface that does not move is written once; one that
//     moves has its corners written again in place at each time. At a change of epoch the surface is the new epoch's,
//     with nothing blended across. A face with a corner the run does not give at the time is not drawn.
//   - A sheet whose faces are entities (the cells of a sheet) has the seam between two faces drawn: a thin line along
//     each face's outline, so that the cells read as cells. A body's surface with no face entities has no outlines.
//   - A sheet whose faces are entities and that says it is flat (`flat: true`) is drawn as a thin slab (SlabMesh): each
//     cell a prism, its top where the recorded vertices are, its bottom below it along the surface frame's -z by the
//     slab's depth, which is the picture's own (SLAB: an eighth of the size of the sheet's cells in its first epoch, at
//     that epoch's start, the same for every cell and every epoch, `sheetDepth`), and walls where they can be seen: along
//     the sheet's rim, and, in an epoch whose vertices may be missing, along every edge, so that a cell that is not drawn
//     leaves its neighbours' sides in sight. The seams stay on the top. Any other surface is drawn as a skin (EpochMesh),
//     as one body's surface is, flat or not.
//   - Colour by value: a quantity on faces colours each face; a quantity on vertices colours each vertex and blends
//     across the face (a face with a corner that has no value is drawn in the look of no value: it cannot be blended);
//     a category on vertices gives each vertex's tone to the part of each face nearest it, up to the middles of its edges
//     and the face's middle, as a tube gives each point's to the half of each link beside it; an entity's quantity colours
//     the face of each entity of a sheet, or, where the track records the surface's own entity, the whole surface. An
//     element with no value is drawn in the look of no value (spatial_finish.js), never in a colour of the scale.
//   - The finish's rings, for an illustration, and the bands of no value run as straight lines across each face, at the
//     finish's spacing: lines of one distance along the frame's x (or its y, for a face across x) turned into the face's
//     own plane, so that on a flat sheet they are one unbroken set of parallel lines. They are fixed on the surface where
//     its epoch is first drawn, and move with it.
//   - A press on a face picks it: the entity of a sheet's face, or the face itself, by its epoch and its place.
//
// Placing it at a time makes nothing that grows with its faces: the buffers, and the scratch colour by value writes
// into, are each epoch's own, made once.

import * as T from "../three.js";
import { cellSize, edgeTwins, faceNormal } from "./spatial_edges.js";
import { ringSpacing } from "./spatial_finish.js";
import { toPicture, unitForm } from "./spatial_forms.js";
import { entityId, faceId } from "./spatial_ids.js";
import { EdgeJunctions, sheetJoins, wayOf } from "./spatial_junctions.js";
import { SeamRods, TableJoins, faceIdOf, faceLives, facePopulationsOf, faceTable, facesNamed, joinTables, joiningOf, junctionPick } from "./spatial_sheet.js";

/** The seams' tone and how strongly they are drawn, in each theme: a thin line a little darker than any face. */
const SEAM = { light: { colour: "#1f262d", opacity: 0.55 }, dark: { colour: "#020405", opacity: 0.7 } };

/** What joins what in an epoch, cut into triangles: its corners' indices, three for each triangle. Held for each epoch's faces. */
const CUTS = new WeakMap();

/** How thick a flat sheet's slab is drawn, in the size of its cells (`sheetDepth`): the picture's own choice. */
export const SLAB = 1 / 8;

/** Whether a surface's domain (its declaration, as the view gives it) is drawn as a slab: it says it is flat, and its faces are entities, or a population's members, in some epoch. */
export const slabbed = (domain) => domain?.flat === true && (domain.epochs ?? []).some(facesNamed);

/** When a sheet's depth is read: the start of its first epoch. */
export const firstStart = (domain) => Math.min(...(domain?.epochs ?? []).map((epoch) => epoch.start_s));

const SIZES = new WeakMap(); // a run -> Map(domain id -> the size of its cells)

/**
 * The size of a sheet's cells, in the run's length unit, as the picture's own sizes are reckoned from it (a slab's depth;
 * a junction's band, spatial_junctions.js): the square root of their mean area (spatial_edges.js, cellSize) in its first
 * epoch, at that epoch's start; one number for the sheet, whatever time is shown first, found once for each run and
 * held. Null while the surface at that time is not read: the view reads it before it fits its picture (spatial_kinds.js,
 * `firstReads`). `found`, where given, is the surface at a time a scene shows before then (a check without the view): the
 * size is then taken from it, and held.
 */
export function sheetSize(run, domainId, found = null) {
  let held = SIZES.get(run);
  if (!held) SIZES.set(run, (held = new Map()));
  if (held.has(domainId)) return held.get(domainId);
  const domain = (run.view?.domains ?? []).find((item) => item.domain_id === domainId);
  const first = domain ? run.surface(domainId, firstStart(domain)) : null;
  const from = first?.vertices ? first : found?.vertices ? found : null;
  if (!from) return null;
  const size = cellSize(from);
  held.set(domainId, size);
  return size;
}

/** How deep a flat sheet's slab is drawn, in the run's length unit: SLAB of the size of its cells (sheetSize); null until that is known. */
export function sheetDepth(run, domainId, found = null) {
  const size = sheetSize(run, domainId, found);
  return size === null ? null : SLAB * size;
}

/**
 * An epoch's faces cut into triangles, by their corners (a corner is a face's place in faceVertices): a triangle as it
 * is; a polygon in its own plane, by ear cutting, which takes a face that is not convex as it is. A face that is not a
 * polygon (its corners in one line) gives fewer triangles, or none. Made once for each epoch's faces and held.
 */
export function cutFaces(faceOffsets, faceVertices, vertices) {
  const held = CUTS.get(faceVertices);
  if (held) return held;
  // A face's corners in its own plane are written into points made once for the whole cut, the most any face has (a large
  // sheet's faces are many: no point is made for a face's corner).
  const faces = faceOffsets.length - 1, out = [], normal = [0, 0, 0], u = [0, 0, 0], v = [0, 0, 0], pool = [], contour = [];
  for (let f = 0; f < faces; f += 1) {
    const start = faceOffsets[f], n = faceOffsets[f + 1] - start;
    if (n === 3) {
      out.push(start, start + 1, start + 2);
      continue;
    }
    // The face's plane: its normal, and two directions across it, u and v = normal x u.
    faceNormal(faceOffsets, faceVertices, vertices, f, normal);
    const size = Math.hypot(normal[0], normal[1], normal[2]) || 1;
    for (let k = 0; k < 3; k += 1) normal[k] /= size;
    const ax = Math.abs(normal[0]), ay = Math.abs(normal[1]), az = Math.abs(normal[2]);
    const e = ax <= ay && ax <= az ? [1, 0, 0] : ay <= az ? [0, 1, 0] : [0, 0, 1];
    u[0] = e[1] * normal[2] - e[2] * normal[1];
    u[1] = e[2] * normal[0] - e[0] * normal[2];
    u[2] = e[0] * normal[1] - e[1] * normal[0];
    v[0] = normal[1] * u[2] - normal[2] * u[1];
    v[1] = normal[2] * u[0] - normal[0] * u[2];
    v[2] = normal[0] * u[1] - normal[1] * u[0];
    contour.length = 0;
    for (let c = 0; c < n; c += 1) {
      const p = faceVertices[start + c] * 3;
      if (c === pool.length) pool.push(new T.Vector2());
      contour.push(pool[c].set(vertices[p] * u[0] + vertices[p + 1] * u[1] + vertices[p + 2] * u[2], vertices[p] * v[0] + vertices[p + 1] * v[1] + vertices[p + 2] * v[2]));
    }
    for (const [a, b, c] of T.ShapeUtils.triangulateShape(contour, [])) out.push(start + a, start + b, start + c);
  }
  const cut = Uint32Array.from(out);
  CUTS.set(faceVertices, cut);
  return cut;
}

/**
 * One epoch of a surface as a mesh, built the first time the epoch is shown. `found` is the surface at that time, as
 * the reader gives it; `layout` is "corners" (a vertex of the mesh for each corner of a face) or "regions" (four for
 * each corner: the corner, the middle of the edge after it, the face's middle, and the middle of the edge before it,
 * for a category on vertices); `seams` whether the faces' outlines are drawn; `scale` the picture's units for one of the
 * run's. Its places are held about `centre`, the middle of the epoch's vertices where it is built, in the surface's frame.
 * Drawn as it is, it is a skin: each face once, both of its sides. What a kind of mesh adds below its faces (SlabMesh) it
 * adds through `configure`, `write`, `dressFace`, `apply`, `tint` and `dispose`; `vertexTotal`, `indices` and `bound` say how
 * many vertices it has, its triangles, and its bounds.
 */
export class EpochMesh {
  constructor(found, options) {
    const { faceOffsets, faceVertices, vertices } = found, { seams, tone } = options;
    this.configure(options);
    this.epoch = found.epoch;
    this.faceCount = found.faceCount;
    this.vertexCount = found.vertexCount;
    this.faceOffsets = faceOffsets;
    this.faceVertices = faceVertices;
    const corners = faceVertices.length, per = this.layout === "regions" ? 4 : 1, count = corners * per;
    this.per = per; // the mesh's vertices for each corner of a face
    this.count = count; // the vertices of its faces as recorded: corners x per
    this.total = this.vertexTotal(); // and every vertex of the mesh, those below its faces with them
    // Each vertex of the mesh: the face it lies on, for picking.
    this.faceOf = new Uint32Array(this.total);
    for (let f = 0; f < this.faceCount; f += 1) this.faceOf.fill(f, faceOffsets[f] * per, faceOffsets[f + 1] * per);
    // The middle it is held about: the middle of the box of the vertices given.
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity], valid = found.valid;
    for (let k = 0; k < this.vertexCount; k += 1) {
      if (valid && !valid[k]) continue;
      for (let n = 0; n < 3; n += 1) {
        low[n] = Math.min(low[n], vertices[k * 3 + n]);
        high[n] = Math.max(high[n], vertices[k * 3 + n]);
      }
    }
    this.centre = Float64Array.from(low, (value, n) => (Number.isFinite(value) ? (value + high[n]) / 2 : 0));
    this.box = new Float64Array(6); // the box of the vertices given at the time last written, in the picture: low x, y, z, high x, y, z
    const total = this.total;
    this.position = new Float32Array(total * 3);
    this.normal = new Float32Array(total * 3);
    this.colour = new Float32Array(total * 3);
    this.look = new Float32Array(total * 4);
    this.geometry = new T.BufferGeometry();
    const dynamic = (array, size) => new T.BufferAttribute(array, size).setUsage(T.DynamicDrawUsage);
    this.geometry.setAttribute("position", dynamic(this.position, 3));
    this.geometry.setAttribute("normal", new T.BufferAttribute(this.normal, 3));
    this.geometry.setAttribute("color", dynamic(this.colour, 3));
    this.geometry.setAttribute("aSpLook", dynamic(this.look, 4));
    this.geometry.setIndex(new T.BufferAttribute(this.indices(found), 1));
    this.geometry.boundingSphere = new T.Sphere();
    // The seams: a line along each edge of each face, two of the mesh's places for each.
    this.lines = seams ? new Float32Array(corners * 6) : null;
    this.seams = null;
    if (seams) {
      this.seams = new T.BufferGeometry();
      this.seams.setAttribute("position", dynamic(this.lines, 3));
      this.seams.boundingSphere = this.geometry.boundingSphere;
    }
    this.write(vertices, valid);
    this.dress(vertices, valid);
    for (let k = 0; k < total; k += 1) tone.toArray(this.colour, k * 3);
    // Colour by value: each element's colour (linear) and whether it has none, made the first time it is painted.
    this.faceRGB = null;
    // What was painted last (the track, the scale, and the reader's row, segment and status), so that a repaint of the
    // same saved or held row is left out.
    this.paintedTrack = null;
    this.paintedScale = null;
    this.paintedRow = -1;
    this.paintedSegment = null;
    this.paintedStatus = null;
  }

  /** What the mesh is told when it is made, before anything of it is: how it is laid out, and the picture's scale. */
  configure({ layout, scale }) {
    this.layout = layout;
    this.scale = scale;
  }

  /** How many vertices the mesh has: one for each corner of a face, or four for each in "regions". */
  vertexTotal() {
    return this.count;
  }

  /** The triangles of the mesh, by its vertices: the faces' cut ("corners"), or two for each corner's region ("regions"). */
  indices(found) {
    const corners = this.faceVertices.length, large = this.total > 65535;
    if (this.layout === "corners") {
      const cut = cutFaces(found.faceOffsets, found.faceVertices, found.vertices);
      return large ? cut : Uint16Array.from(cut);
    }
    const index = large ? new Uint32Array(corners * 6) : new Uint16Array(corners * 6);
    for (let c = 0; c < corners; c += 1) {
      index[c * 6] = index[c * 6 + 3] = c * 4;
      index[c * 6 + 1] = c * 4 + 1;
      index[c * 6 + 2] = index[c * 6 + 4] = c * 4 + 2;
      index[c * 6 + 5] = c * 4 + 3;
    }
    return index;
  }

  /**
   * Write the mesh's places from the vertices' places in the surface's frame (three numbers each) and which are given
   * (`valid`, or null for all): each corner about the middle, at the picture's scale; a face with a corner not given is
   * folded to one point, so that it is not drawn. Its bounds follow, for picking.
   */
  write(vertices, valid) {
    const { faceOffsets, faceVertices, position, centre, scale } = this, per = this.layout === "regions" ? 4 : 1, masked = valid ?? null, alive = this.faceMask ?? null;
    const cx = centre[0], cy = centre[1], cz = centre[2], corners = faceVertices.length, step = per * 3;
    // Every corner's place, in one pass.
    for (let c = 0, g = 0; c < corners; c += 1, g += step) {
      const p = faceVertices[c] * 3;
      position[g] = (vertices[p] - cx) * scale;
      position[g + 1] = (vertices[p + 1] - cy) * scale;
      position[g + 2] = (vertices[p + 2] - cz) * scale;
    }
    // A face with a corner not given at the time folded to one point, and a large sheet's face whose member is not alive
    // then (`faceMask`, SurfaceDrawing.read); the regions of the others' corners.
    if (masked !== null || per === 4 || alive !== null) {
      for (let f = 0, faces = this.faceCount; f < faces; f += 1) {
        const start = faceOffsets[f], end = faceOffsets[f + 1];
        let given = alive === null || alive[f] !== 0;
        if (masked !== null) for (let c = start; c < end && given; c += 1) given = masked[faceVertices[c]] !== 0;
        if (!given) position.fill(0, start * step, end * step);
        else if (per === 4) this.regions(vertices, start, end);
      }
    }
    // A face that was not given when the epoch was first drawn is dressed the first time it is.
    if (this.late?.length) this.dressLate(vertices, masked);
    // Its bounds: the box of the vertices given.
    let lx = Infinity, ly = Infinity, lz = Infinity, hx = -Infinity, hy = -Infinity, hz = -Infinity;
    for (let k = 0, p = 0, count = this.vertexCount; k < count; k += 1, p += 3) {
      if (masked !== null && masked[k] === 0) continue;
      const x = vertices[p], y = vertices[p + 1], z = vertices[p + 2];
      if (x < lx) lx = x;
      if (x > hx) hx = x;
      if (y < ly) ly = y;
      if (y > hy) hy = y;
      if (z < lz) lz = z;
      if (z > hz) hz = z;
    }
    const box = this.box;
    box[0] = (lx - cx) * scale;
    box[1] = (ly - cy) * scale;
    box[2] = (lz - cz) * scale;
    box[3] = (hx - cx) * scale;
    box[4] = (hy - cy) * scale;
    box[5] = (hz - cz) * scale;
    if (this.lines) {
      // Each face's outline: from each corner to the next, as the mesh's places hold them.
      const lines = this.lines;
      for (let f = 0; f < this.faceCount; f += 1) {
        const start = faceOffsets[f], end = faceOffsets[f + 1];
        for (let c = start; c < end; c += 1) {
          const a = c * per * 3, b = (c + 1 < end ? c + 1 : start) * per * 3;
          lines[c * 6] = position[a];
          lines[c * 6 + 1] = position[a + 1];
          lines[c * 6 + 2] = position[a + 2];
          lines[c * 6 + 3] = position[b];
          lines[c * 6 + 4] = position[b + 1];
          lines[c * 6 + 5] = position[b + 2];
        }
      }
      this.seams.attributes.position.needsUpdate = true;
    }
    this.geometry.attributes.position.needsUpdate = true;
    this.bound();
  }

  /** Its bounds, for picking: the sphere about the box of what is drawn (`box`, in the picture), or none where nothing is given. */
  bound() {
    const box = this.box, lx = box[0], ly = box[1], lz = box[2], hx = box[3], hy = box[4], hz = box[5], sphere = this.geometry.boundingSphere;
    if (lx <= hx) {
      sphere.center.set((lx + hx) / 2, (ly + hy) / 2, (lz + hz) / 2);
      sphere.radius = Math.hypot(hx - lx, hy - ly, hz - lz) / 2;
    } else {
      sphere.center.set(0, 0, 0);
      sphere.radius = 0;
    }
  }

  /**
   * The places of a face's corners' regions, its corners written: for each corner, the middle of the edge after it, the
   * face's middle and the middle of the edge before it, about the epoch's middle at the picture's scale.
   */
  regions(vertices, start, end) {
    const { faceVertices, position, centre, scale } = this, n = end - start;
    let mx = 0, my = 0, mz = 0;
    for (let c = start; c < end; c += 1) {
      const p = faceVertices[c] * 3;
      mx += vertices[p];
      my += vertices[p + 1];
      mz += vertices[p + 2];
    }
    mx = (mx / n - centre[0]) * scale;
    my = (my / n - centre[1]) * scale;
    mz = (mz / n - centre[2]) * scale;
    for (let c = start; c < end; c += 1) {
      const p = faceVertices[c] * 3, after = faceVertices[c + 1 < end ? c + 1 : start] * 3, before = faceVertices[c > start ? c - 1 : end - 1] * 3, g = c * 12;
      for (let k = 0; k < 3; k += 1) {
        position[g + 3 + k] = ((vertices[p + k] + vertices[after + k]) / 2 - centre[k]) * scale;
        position[g + 9 + k] = ((vertices[p + k] + vertices[before + k]) / 2 - centre[k]) * scale;
      }
      position[g + 6] = mx;
      position[g + 7] = my;
      position[g + 8] = mz;
    }
  }

  /**
   * What is fixed on the faces where the epoch is first drawn: each face's normal (for the light's shadows; its shading is
   * its own plane's, flat), and the coordinate its finish's rings and the bands of no value run across, along the frame's
   * x (or y) turned into the face's plane, at a spacing from the faces' own size. A face with a corner not given then has
   * no place to be dressed from: it is listed (`late`), and dressed the first time it is drawn (dressLate).
   */
  dress(vertices, valid) {
    const { faceOffsets, faceVertices, look, scale } = this, n = (this.scratch = [0, 0, 0]);
    let sizes = 0, counted = 0;
    this.late = null; // the faces not given where the epoch is first drawn, and a flag for each face that is one of them
    this.lateFlag = null;
    for (let f = 0; f < this.faceCount; f += 1) {
      let given = true;
      if (valid) for (let c = faceOffsets[f]; c < faceOffsets[f + 1] && given; c += 1) given = valid[faceVertices[c]] !== 0;
      if (!given) {
        (this.late ??= []).push(f);
        (this.lateFlag ??= new Uint8Array(this.faceCount))[f] = 1;
        continue;
      }
      faceNormal(faceOffsets, faceVertices, vertices, f, n);
      const length = Math.hypot(n[0], n[1], n[2]);
      if (length > 0) {
        sizes += Math.sqrt(length / 2); // the square root of its area
        counted += 1;
      }
      this.dressFace(f, n);
    }
    const spacing = ringSpacing(counted ? (0.5 * sizes * scale) / counted : 0);
    for (let c = 0; c < this.count; c += 1) {
      look[c * 4 + 1] = 0; // the coordinate is the vertex's own: a mesh's vertices are not those of a unit form
      look[c * 4 + 2] = 0;
      look[c * 4 + 3] = spacing;
    }
    this.spacing = spacing;
  }

  /** One face's normal on each of its mesh's vertices, from `n` (its normal, unnormalized), and its rings' coordinate there. */
  dressFace(f, n) {
    const { faceOffsets, position, normal, look } = this, per = this.layout === "regions" ? 4 : 1, length = Math.hypot(n[0], n[1], n[2]);
    const nx = length > 0 ? n[0] / length : 0, ny = length > 0 ? n[1] / length : 0, nz = length > 0 ? n[2] / length : 1;
    // The frame's x in the face's plane, or its y where x stands nearly across it.
    let dx = 1 - nx * nx, dy = -nx * ny, dz = -nx * nz;
    if (Math.hypot(dx, dy, dz) < 0.3) {
      dx = -ny * nx;
      dy = 1 - ny * ny;
      dz = -ny * nz;
    }
    const across = Math.hypot(dx, dy, dz) || 1;
    for (let c = faceOffsets[f] * per; c < faceOffsets[f + 1] * per; c += 1) {
      normal[c * 3] = nx;
      normal[c * 3 + 1] = ny;
      normal[c * 3 + 2] = nz;
      look[c * 4] = (position[c * 3] * dx + position[c * 3 + 1] * dy + position[c * 3 + 2] * dz) / across;
    }
  }

  /**
   * Dress each face of `late` that is given now, as it would have been where the epoch was first drawn, from its places
   * just written, and take it off the list (in place: nothing is made). Its spacing is the epoch's, found then.
   */
  dressLate(vertices, valid) {
    const { late, lateFlag, faceOffsets, faceVertices } = this, n = this.scratch;
    let kept = 0;
    for (let k = 0; k < late.length; k += 1) {
      const f = late[k];
      let given = true;
      if (valid) for (let c = faceOffsets[f]; c < faceOffsets[f + 1] && given; c += 1) given = valid[faceVertices[c]] !== 0;
      if (!given) {
        late[kept++] = f;
        continue;
      }
      faceNormal(faceOffsets, faceVertices, vertices, f, n);
      lateFlag[f] = 0;
      this.dressFace(f, n);
    }
    if (kept === late.length) return;
    late.length = kept;
    this.geometry.attributes.normal.needsUpdate = true;
    this.geometry.attributes.aSpLook.needsUpdate = true;
  }

  /** The scratch colour by value writes into: each face's and each vertex's colour (linear) and whether it has none. */
  get paints() {
    if (!this.faceRGB) {
      this.faceRGB = new Float32Array(this.faceCount * 3);
      this.faceBlank = new Uint8Array(this.faceCount);
      this.vertexRGB = new Float32Array(this.vertexCount * 3);
      this.vertexBlank = new Uint8Array(this.vertexCount);
      this.shownBlank = new Uint8Array(this.faceCount); // whether each face's corners are drawn in the look of no value now
      this.slots = null; // each face's place among the entities of the quantity that colours it, made where an entity's quantity does
    }
    return this;
  }

  /**
   * Colour the mesh's vertices: each from its face's colour (`by` "face"), or its corner's vertex's ("vertex"), with the
   * look of no value where its face, or its vertex for a corner's region, has none. Each loop face by face, corner by
   * corner; the look of a face is written only where its being without a value changed.
   */
  apply(by) {
    const { colour, look, faceOffsets, faceVertices, faceRGB, faceBlank, vertexRGB, vertexBlank, shownBlank } = this, per = this.layout === "regions" ? 4 : 1, faces = this.faceCount;
    let changed = false;
    if (by === "face" || per === 1) {
      const from = by === "face" ? faceRGB : vertexRGB;
      for (let f = 0; f < faces; f += 1) {
        const start = faceOffsets[f], end = faceOffsets[f + 1];
        if (by === "face") {
          const r = from[f * 3], g = from[f * 3 + 1], b = from[f * 3 + 2];
          for (let k = start * per * 3, stop = end * per * 3; k < stop; k += 3) {
            colour[k] = r;
            colour[k + 1] = g;
            colour[k + 2] = b;
          }
        } else {
          for (let c = start; c < end; c += 1) {
            const v = faceVertices[c] * 3;
            colour[c * 3] = from[v];
            colour[c * 3 + 1] = from[v + 1];
            colour[c * 3 + 2] = from[v + 2];
          }
        }
        const blank = faceBlank[f];
        if (shownBlank[f] !== blank) {
          for (let k = start * per; k < end * per; k += 1) look[k * 4 + 2] = blank;
          shownBlank[f] = blank;
          changed = true;
        }
      }
    } else {
      // A category on the vertices: each corner's region in its vertex's tone, or the look of no value where it has none.
      for (let c = 0, corners = faceVertices.length; c < corners; c += 1) {
        const v = faceVertices[c], r = vertexRGB[v * 3], g = vertexRGB[v * 3 + 1], b = vertexRGB[v * 3 + 2], blank = vertexBlank[v];
        for (let k = c * 4; k < c * 4 + 4; k += 1) {
          colour[k * 3] = r;
          colour[k * 3 + 1] = g;
          colour[k * 3 + 2] = b;
          if (look[k * 4 + 2] !== blank) {
            look[k * 4 + 2] = blank;
            changed = true;
          }
        }
      }
    }
    this.geometry.attributes.color.needsUpdate = true;
    if (changed) this.geometry.attributes.aSpLook.needsUpdate = true;
    return changed;
  }

  /** Its tone where nothing colours it by value, every vertex's. */
  tint(tone) {
    for (let g = 0; g < this.total; g += 1) tone.toArray(this.colour, g * 3);
    this.geometry.attributes.color.needsUpdate = true;
    this.paintedTrack = null; // painted by value again at the next time
  }

  dispose() {
    this.geometry.dispose();
    this.seams?.dispose();
  }
}

/**
 * One epoch of a flat sheet of cells drawn as a thin slab (the lead's decision 12; docs/spatial_replay_v2/SURFACES.md, "How
 * a sheet is drawn"): each cell a prism. Its top is the skin's faces as they are (EpochMesh), where the recorded vertices
 * are. Its bottom is the same geometry drawn again `depth` lower along the surface frame's -z (the frame in which a flat
 * sheet's vertices have one height), by a mesh of its own in the drawing (SurfaceDrawing, `bottom`): it costs no vertex,
 * no copy and no upload of its own, and its colours and looks are the top's. Its walls are a geometry of their own
 * (`walls`): for each top vertex a wall stands on, that vertex and the one `depth` below it, and two triangles between
 * an edge of a face's top and the same edge below it. Walls stand on the sheet's rim (an edge no other face has,
 * edgeTwins), and, where the epoch's vertices may be missing (`folds`), on every edge of every face: a face with a corner
 * not given is folded to one point, its walls with it, and its neighbours' walls on the edges it shared are then in
 * sight. A wall inside the sheet, between two faces drawn, stands where both faces' tops cover it. The top's normals are
 * the frame's +z, whichever way round a face's vertices go, and a wall's run outward from its face's middle, for the
 * light's shadows; its shading is each triangle's own plane's, flat, as a skin's is.
 */
export class SlabMesh extends EpochMesh {
  /** `depth` is the slab's depth in the run's unit (sheetDepth), `folds` whether a face of the epoch may not be drawn. */
  configure(options) {
    super.configure(options);
    this.depth = options.depth * options.scale; // in the picture's units
    this.folds = Boolean(options.folds);
  }

  constructor(found, options) {
    super(found, options); // its top, as a skin's
    this.makeWalls();
    this.writeWalls();
    this.dressWalls();
    this.applyWalls(true);
  }

  /**
   * The walls' geometry: each top vertex a wall stands on (`wallSource`), given two of its own, its place and the place
   * `depth` below it; each wall two triangles from the top's segment (s, t) to the one below. A corner's wall is one
   * segment, from it to the next corner; laid out by regions, two, each in its own corner's tone (from the corner to its
   * edge's middle, and from the next corner's edge middle to that corner). Made once for the epoch.
   */
  makeWalls() {
    const { faceOffsets, faceVertices, per, folds, count } = this, { twin } = edgeTwins(faceOffsets, faceVertices);
    const slot = new Int32Array(count).fill(-1), sources = [], pairs = [];
    const use = (g) => (slot[g] >= 0 ? slot[g] : (slot[g] = sources.push(g) - 1));
    // Each face's wall vertices are its own corners', made in its turn: one run of `wallSource` for each face (wallStart).
    this.wallStart = new Uint32Array(this.faceCount + 1);
    for (let f = 0; f < this.faceCount; f += 1) {
      const start = faceOffsets[f], end = faceOffsets[f + 1];
      this.wallStart[f] = sources.length;
      for (let c = start; c < end; c += 1) {
        if (!folds && twin[c] >= 0) continue;
        const next = c + 1 < end ? c + 1 : start;
        if (per === 1) pairs.push(use(c), use(next));
        else pairs.push(use(c * 4), use(c * 4 + 1), use(next * 4 + 3), use(next * 4));
      }
    }
    const n = sources.length, vertices = 2 * n;
    this.wallStart[this.faceCount] = n;
    this.wallSource = Uint32Array.from(sources);
    this.wallPosition = new Float32Array(vertices * 3);
    this.wallNormal = new Float32Array(vertices * 3);
    this.wallColour = new Float32Array(vertices * 3);
    this.wallLook = new Float32Array(vertices * 4);
    this.wallFaceOf = new Uint32Array(vertices);
    for (let k = 0; k < n; k += 1) this.wallFaceOf[2 * k] = this.wallFaceOf[2 * k + 1] = this.faceOf[sources[k]];
    const index = new (vertices > 65535 ? Uint32Array : Uint16Array)(pairs.length * 3);
    for (let w = 0, at = 0; w < pairs.length; w += 2, at += 6) {
      const a = 2 * pairs[w], b = 2 * pairs[w + 1];
      index[at] = a;
      index[at + 1] = b;
      index[at + 2] = b + 1;
      index[at + 3] = a;
      index[at + 4] = b + 1;
      index[at + 5] = a + 1;
    }
    const dynamic = (array, size) => new T.BufferAttribute(array, size).setUsage(T.DynamicDrawUsage);
    this.walls = new T.BufferGeometry();
    this.walls.setAttribute("position", dynamic(this.wallPosition, 3));
    this.walls.setAttribute("normal", new T.BufferAttribute(this.wallNormal, 3));
    this.walls.setAttribute("color", dynamic(this.wallColour, 3));
    this.walls.setAttribute("aSpLook", dynamic(this.wallLook, 4));
    this.walls.setIndex(new T.BufferAttribute(index, 1));
    this.walls.boundingSphere = new T.Sphere();
  }

  /** The top as the skin writes it, and its walls from it: a folded face's walls fold with it. */
  write(vertices, valid) {
    super.write(vertices, valid);
    if (this.walls) this.writeWalls();
  }

  /** Each wall vertex at its top vertex's place, and `depth` below it; the walls' bounds the top's box down to its bottom. */
  writeWalls() {
    const { wallSource, wallPosition, position, depth } = this;
    for (let k = 0, n = wallSource.length; k < n; k += 1) {
      const g = wallSource[k] * 3, at = k * 6;
      wallPosition[at] = wallPosition[at + 3] = position[g];
      wallPosition[at + 1] = wallPosition[at + 4] = position[g + 1];
      wallPosition[at + 2] = position[g + 2];
      wallPosition[at + 5] = position[g + 2] - depth;
    }
    this.walls.attributes.position.needsUpdate = true;
    const box = this.box, sphere = this.walls.boundingSphere;
    if (box[0] <= box[3]) {
      sphere.center.set((box[0] + box[3]) / 2, (box[1] + box[4]) / 2, (box[2] - depth + box[5]) / 2);
      sphere.radius = Math.hypot(box[3] - box[0], box[4] - box[1], box[5] - box[2] + depth) / 2;
    } else sphere.set(sphere.center.set(0, 0, 0), 0);
  }

  /**
   * A face's top normals +z; and, where the face is dressed after its walls were made (dressLate: it was not given where
   * the epoch was first drawn), its walls with it.
   */
  dressFace(f, n) {
    super.dressFace(f, n);
    const { normal, faceOffsets, per } = this;
    for (let c = faceOffsets[f] * per; c < faceOffsets[f + 1] * per; c += 1) {
      normal[c * 3] = normal[c * 3 + 1] = 0;
      normal[c * 3 + 2] = 1;
    }
    if (!this.walls) return;
    this.dressFaceWalls(f);
    this.walls.attributes.normal.needsUpdate = true;
    this.walls.attributes.aSpLook.needsUpdate = true;
  }

  /** The walls of every face dressed where the epoch is first drawn; a face not given then has its walls dressed with it, later. */
  dressWalls() {
    for (let f = 0; f < this.faceCount; f += 1) if (!this.lateFlag?.[f]) this.dressFaceWalls(f);
    this.walls.attributes.aSpLook.needsUpdate = true;
  }

  /** Each wall vertex of a face turned outward from the face's middle, across the frame's z; its looks its top vertex's. */
  dressFaceWalls(f) {
    const { wallSource, wallNormal, wallLook, wallStart, position, look, faceOffsets, per } = this, start = faceOffsets[f], end = faceOffsets[f + 1];
    if (wallStart[f] === wallStart[f + 1]) return;
    let mx = 0, my = 0;
    for (let c = start; c < end; c += 1) {
      mx += position[c * per * 3];
      my += position[c * per * 3 + 1];
    }
    mx /= end - start;
    my /= end - start;
    for (let k = wallStart[f]; k < wallStart[f + 1]; k += 1) {
      const g = wallSource[k], dx = position[g * 3] - mx, dy = position[g * 3 + 1] - my, size = Math.hypot(dx, dy) || 1;
      for (let v = 2 * k; v <= 2 * k + 1; v += 1) {
        wallNormal[v * 3] = dx / size;
        wallNormal[v * 3 + 1] = dy / size;
        wallNormal[v * 3 + 2] = 0;
        for (let m = 0; m < 4; m += 1) wallLook[v * 4 + m] = look[g * 4 + m];
      }
    }
  }

  /** The top coloured as the skin's is, and each wall vertex as its top vertex; its look of no value where that changed. */
  apply(by) {
    const changed = super.apply(by);
    if (this.walls) this.applyWalls(changed);
    return changed;
  }

  applyWalls(looks) {
    const { wallSource, wallColour, wallLook, colour, look } = this;
    for (let k = 0, n = wallSource.length; k < n; k += 1) {
      const g = wallSource[k], at = k * 6;
      wallColour[at] = wallColour[at + 3] = colour[g * 3];
      wallColour[at + 1] = wallColour[at + 4] = colour[g * 3 + 1];
      wallColour[at + 2] = wallColour[at + 5] = colour[g * 3 + 2];
      if (looks) wallLook[k * 8 + 2] = wallLook[k * 8 + 6] = look[g * 4 + 2];
    }
    this.walls.attributes.color.needsUpdate = true;
    if (looks) this.walls.attributes.aSpLook.needsUpdate = true;
  }

  /** Its tone where nothing colours it by value, every vertex's, its walls' too. */
  tint(tone) {
    super.tint(tone);
    if (this.walls) this.applyWalls(false);
  }

  dispose() {
    super.dispose();
    this.walls.dispose();
  }
}

/**
 * A surface shape's drawing (spatial_kinds.js, SurfaceKind): one mesh, whose geometry is the epoch's in force at the time,
 * with the seams of a sheet's faces as its child, a slab's bottom and its walls (SlabMesh) as two more, and the junctions
 * drawn on its edges (spatial_junctions.js, EdgeJunctions), each epoch's, as children too. `index` is the shape's place in its scene's list; `finish` the finish its
 * faces are drawn in here (faint glass where colour carries a quantity that does not cover them), `own` its own finish.
 */
export class SurfaceDrawing {
  constructor(shape, index, { finish, own = finish, scale, run, see = false }) {
    this.shape = shape;
    this.index = index;
    this.finish = finish;
    this.own = own;
    this.see = see; // drawn see-through: its glass's near side is its mesh, and its far side a child of the mesh
    this.scale = scale;
    this.run = run;
    this.domainId = shape.domain_id;
    this.meshes = new Map(); // each epoch's mesh, by its id, once it is shown
    this.found = null; // the surface at the time last read
    this.current = null; // the mesh of its epoch then
    this.tone = new T.Color(1, 1, 1);
    this.mesh = null;
    this.seams = null;
    // Whether its faces' seams are drawn in some epoch: where its faces are entities, as a sheet's cells are; and whether
    // it is drawn as a slab, where it says it is flat too, and how deep (sheetDepth, found once for the run's sheet).
    const domain = (run.view?.domains ?? []).find((item) => item.domain_id === shape.domain_id);
    this.seamed = (domain?.epochs ?? []).some(facesNamed);
    this.slab = slabbed(domain);
    this.Mesh = this.slab ? SlabMesh : EpochMesh;
    this.depth = this.slab ? sheetDepth(run, shape.domain_id) : 0;
    // The junctions it draws on its edges: those whose two ends are its cells and that have no shape of their own; each
    // epoch's, once it is shown. A large sheet's (spatial_sheet.js): the rows of the populations that join its cells
    // (`joining`), each epoch's with their tables then, on its edges and by their seams.
    this.joins = this.seamed ? sheetJoins(run, new Set((domain?.epochs ?? []).flatMap((epoch) => epoch.face_entity_ids ?? []))) : [];
    this.facePopulations = facePopulationsOf(domain);
    this.joining = this.seamed ? joiningOf(run, this.facePopulations) : [];
    this.edges = new Map();
    this.edgesNow = null;
    this.rods = new Map(); // a large sheet's seams (SeamRods), by the same key as its edges'
    this.rodsNow = null;
    this.units = null; // the unit forms its junctions are drawn with: { box, cone }
    this.size = null; // its cells' size (sheetSize), for its junctions' sizes
    this.bandTone = new T.Color(1, 1, 1); // its junctions' bands' tone where nothing colours them, and their arrows' (tint)
    this.wayTone = new T.Color(0, 0, 0);
    this.seamTone = new T.Color(1, 1, 1); // a large sheet's seams' tone where nothing colours them: what the run records'
    this.valueColour = new T.Color(); // scratch: a seam's colour by value
  }

  /**
   * Whether a face of an epoch may not be drawn at some time: its vertices move, and the track that moves them has a mask
   * in that epoch (a vertex may then be missing, and the faces round it are not drawn).
   */
  folds(found) {
    if (found.status === "static") return false;
    const track = this.run.tracks.get(found.track);
    return [...(track?.entries.values() ?? [])].some((entry) => entry?.epoch === found.epoch && Boolean(entry.arrays.validity));
  }

  /**
   * Its mesh, in the scene's material for its finish, open and flat-shaded, and the seams' lines as the mesh's child. How
   * it is laid out and coloured follows the quantity that colours the scene, which a scene keeps for its whole life.
   */
  make(scene) {
    const track = scene.colouring && scene.covered[this.index] ? scene.colouring.track : null;
    this.by = track ? track.axis : null; // "face", "vertex", "entity", or null where nothing colours it
    // A quantity of junctions colours the junctions drawn on its edges, which its faces are not: it is painted for them
    // (`alsoPainted`), its faces drawn as faint glass. Their bands are in its own finish where they are coloured or nothing
    // is, faint glass where another quantity colours the picture; a quantity that is directed gives each an arrow.
    const colouring = scene.colouring, ofJunctions = colouring && colouring.memberAt >= 0 && colouring.track?.axis === "entity" ? colouring.track : null;
    const recorded = ofJunctions?.entities ? new Set(ofJunctions.entities) : null;
    this.junctionTrack = (recorded && this.joins.some((junction) => recorded.has(junction.id))) || (ofJunctions?.population && this.joining.includes(ofJunctions.population)) ? ofJunctions : null;
    this.alsoPainted = Boolean(this.junctionTrack);
    this.bandFinish = colouring && !this.junctionTrack ? "faded" : this.own;
    this.way = wayOf(this.junctionTrack);
    this.scene = scene; // a large sheet's seams are made in it as their tables are read (seamsOf)
    if (this.joins.length || this.joining.length) {
      this.bandMaterial = scene.material(this.bandFinish, false, true);
      this.arrowMaterial = scene.material("ink", false, true);
      this.units = { box: unitForm("box", 0), dart: unitForm("dart", 0) }; // a dart is flat: one form at every level
    }
    this.layout = track?.axis === "vertex" && track.categories ? "regions" : "corners";
    this.mesh = new T.Mesh(new T.BufferGeometry(), scene.material(this.finish, true, false));
    this.empty = this.mesh.geometry;
    this.mesh.castShadow = this.mesh.receiveShadow = this.finish !== "faded";
    this.mesh.frustumCulled = false;
    this.mesh.visible = false;
    this.mesh.userData.pick = (hit) => this.pick(scene, hit);
    if (this.see) scene.glaze(this.mesh, this.finish, false);
    this.seamMaterial = new T.LineBasicMaterial({ color: 0x000000, transparent: true, depthWrite: false, toneMapped: false });
    this.seamMaterial.userData.noContact = true;
    this.seams = new T.LineSegments(this.empty, this.seamMaterial);
    this.seams.userData.unpickable = true; // a press goes to the face under it
    this.seams.frustumCulled = false;
    this.seams.visible = false;
    this.mesh.add(this.seams);
    // A slab's bottom, the top's own geometry drawn again below it, and its walls (SlabMesh), each a mesh of its own in
    // the faces' material, under the top's frame; a press on either picks the face it falls on.
    this.bottom = this.walls = null;
    if (this.slab) {
      for (const name of ["bottom", "walls"]) {
        const part = (this[name] = new T.Mesh(this.empty, this.mesh.material));
        // As the top: see-through glass casts no shadow, and takes the shadows of what is round it.
        part.castShadow = this.mesh.castShadow;
        part.receiveShadow = this.mesh.receiveShadow;
        part.frustumCulled = false;
        part.userData.pick = (hit) => this.pick(scene, hit, name === "walls");
        if (this.see) scene.glaze(part, this.finish, false);
        this.mesh.add(part);
      }
    }
    this.setTheme(scene.dark);
    return this.mesh;
  }

  /**
   * The surface at a time: its epoch's mesh, built where this is the first time it is shown, and the corners of a surface
   * that moves written at once (the reader's buffers between two samples are its own until its next call). False where
   * it has no state then.
   */
  read(scene, time, side) {
    const found = (this.found = this.run.surface(this.domainId, time, side));
    if (!found.vertices) {
      this.current = null;
      return false;
    }
    // A large sheet's junctions (spatial_sheet.js): the rows of the tables in force of the populations that join its
    // cells, found again only where one of their epochs changed.
    const joined = found.facePopulation && this.joining.length ? this.joinedAt(time, side) : null;
    if (joined === undefined) {
      this.current = null;
      return false;
    }
    // The key of the epoch's bands and seams: made again only where the surface's epoch or the junctions' tables changed.
    if (joined && (this.keyEpoch !== found.epoch || this.keyJoined !== joined)) {
      this.keyEpoch = found.epoch;
      this.keyJoined = joined;
      this.keyNow = `${found.epoch}|${joined.key}`;
    }
    const key = joined ? this.keyNow : found.epoch;
    let mesh = this.meshes.get(found.epoch), edges = this.edges.get(key), made = false;
    if (!mesh) {
      if (this.slab) this.depth ??= sheetDepth(this.run, this.domainId, found); // a scene made before the sheet's first epoch was read
      // A large sheet's faces are its population's members: the table the epoch names, read once, gives their lives.
      const lives = found.facePopulation ? faceTable(this.run, found, time, side) : null;
      this.meshes.set(found.epoch, (mesh = new this.Mesh(found, { layout: this.layout, seams: Boolean(found.faceEntityIds || found.facePopulation), scale: this.scale, tone: this.tone, depth: this.depth, folds: this.slab && (this.folds(found) || Boolean(found.facePopulation && (!lives || lives.changes))) })));
      mesh.lives = lives;
      made = true;
    }
    if (!edges && (this.joins.length || joined)) {
      this.size ??= sheetSize(this.run, this.domainId, found);
      this.edges.set(key, (edges = new EdgeJunctions(found, joined ? joined.junctions : this.joins, { mesh, slab: this.slab, run: this.run, size: this.size, way: this.way, band: this.bandMaterial, arrow: this.arrowMaterial, units: this.units })));
      edges.tint(this.bandTone, this.wayTone);
      this.mesh.add(edges.group);
      edges.place(found, time, side);
      if (joined) this.rods.set(key, this.seamsOf(joined.junctions));
    } else if (!made && edges && (found.status !== "static" || !edges.fixed)) edges.place(found, time, side); // a sheet that moves, or a junction that holds at some times only
    // A face whose member is not alive at the time is not drawn (faceMask): its mesh is written again where that changed.
    let rewrite = !made && found.status !== "static";
    if (found.facePopulation) {
      const alive = (mesh.alive ??= new Uint8Array(mesh.faceCount)), all = faceLives(this.run, found, mesh.lives, time, side, alive);
      if (!all || mesh.faceMask) rewrite = true;
      mesh.faceMask = all ? null : alive;
    }
    if (rewrite) mesh.write(found.vertices, found.valid);
    this.current = mesh;
    this.edgesNow = edges ?? null;
    this.rodsNow = joined ? (this.rods.get(key) ?? null) : null;
    for (let k = 0; k < (this.rodsNow?.length ?? 0); k += 1) this.rodsNow[k].live(time, side);
    return true;
  }

  /**
   * The rows of the populations of junctions that join a large sheet's cells, at a time, on a side: { epochs, key,
   * junctions } (spatial_sheet.js, TableJoins), held and made again only where the epoch in force of one of them changed;
   * undefined while one's table is not read.
   */
  joinedAt(time, side) {
    const held = this.joined, run = this.run;
    let same = Boolean(held);
    for (let p = 0; same && p < this.joining.length; p += 1) same = run.epoch(this.joining[p].id, time, side)?.epoch_id === held.epochs[p];
    if (same) return held;
    const tables = joinTables(run, this.joining, time, side);
    if (!tables) return undefined;
    const junctions = new TableJoins(tables);
    return (this.joined = { epochs: this.joining.map((population) => run.epoch(population.id, time, side)?.epoch_id), key: junctions.key, junctions });
  }

  /**
   * The seams of a large sheet's junctions (SeamRods): one mesh for each population of them that states any, added to the
   * scene; in the finish its population's `seam_origin` states (an illustration's where its kind is `illustrative`, as a
   * shape's origin chooses, else what the run records) where nothing colours the picture or a quantity of that population
   * does, faint glass where another quantity does.
   */
  seamsOf(junctions) {
    const out = [];
    junctions.tables.forEach(({ population }, p) => {
      const rods = new SeamRods(junctions, p);
      if (!rods.count) return;
      const coloured = this.junctionTrack?.population === population;
      const declared = (Array.isArray(this.run.view?.domains) ? this.run.view.domains : []).find((domain) => domain?.domain_id === (population?.id ?? population));
      const own = declared?.seam_origin?.kind === "illustrative" ? "illustrated" : "recorded";
      rods.make(this.scene, this.scene.colouring && !coloured ? "faded" : own, coloured ? this.way : 0, junctionPick(this.run, junctions));
      rods.tint(this.seamTone, this.wayTone);
      if (this.pixels) rods.setView(this.pixels);
      out.push(rods);
    });
    return out;
  }

  /** In the picture at the time: the epoch's mesh, about the frame's place, turned as the frame is. */
  place(scene, origin) {
    const mesh = this.current, i = this.index;
    if (!mesh || !scene.shown[i]) {
      this.mesh.visible = false;
      this.showRods(null);
      return;
    }
    if (this.mesh.geometry !== mesh.geometry) {
      this.mesh.geometry = mesh.geometry;
      if (this.mesh.userData.back) this.mesh.userData.back.geometry = mesh.geometry;
      this.seams.geometry = mesh.seams ?? this.empty;
      this.seams.visible = Boolean(mesh.seams);
      if (this.bottom) {
        // The slab's bottom: the same geometry, its depth below the top along the frame's -z; its walls their own.
        for (const [part, geometry] of [[this.bottom, mesh.geometry], [this.walls, mesh.walls]]) {
          part.geometry = geometry;
          if (part.userData.back) part.userData.back.geometry = geometry;
        }
        this.bottom.position.set(0, 0, -mesh.depth);
      }
    }
    // The junctions of its epoch then, and no other epoch's; a large sheet's seams too, placed in its frame.
    if (this.shownEdges !== this.edgesNow) {
      if (this.shownEdges) this.shownEdges.group.visible = false;
      if (this.edgesNow) this.edgesNow.group.visible = true;
      this.shownEdges = this.edgesNow;
    }
    const frame = scene.frameAt[i], c = mesh.centre, q = frame.orientation;
    this.showRods(this.rodsNow);
    for (let k = 0; k < (this.rodsNow?.length ?? 0); k += 1) this.rodsNow[k].place(scene, frame, origin);
    toPicture(frame, c[0], c[1], c[2], origin, this.scale, this.mesh.position);
    this.mesh.quaternion.set(q[0], q[1], q[2], q[3]);
    this.mesh.visible = true;
  }

  /** Show a large sheet's seams of the epoch shown (`now`, SeamRods each), and no other's. */
  showRods(now) {
    if (this.shownRods === now) return;
    if (this.shownRods) for (const rods of this.shownRods) rods.show(false);
    if (now) for (const rods of now) rods.show(true);
    this.shownRods = now;
  }

  /**
   * Colour it by the quantity that colours the scene, at the time (the reader's answer is read here, as the card reads it):
   * its faces where the quantity covers them, and the junctions drawn on its edges where it is theirs.
   */
  paint(scene, time, side) {
    const mesh = this.current;
    if (!mesh) return;
    if (this.junctionTrack) {
      const row = scene.colourRow(time, side);
      this.edgesNow?.paint(row, scene.colouring);
      // A large sheet's seams of the population the quantity is of, each by its junction's row.
      for (let k = 0; k < (this.rodsNow?.length ?? 0); k += 1) {
        const rods = this.rodsNow[k];
        if (rods.population !== this.junctionTrack.population) continue;
        this.rodSlots = this.joined.junctions.slotsFor(this.junctionTrack, row, this.rodSlots?.length === this.joined.junctions.count ? this.rodSlots : new Int32Array(this.joined.junctions.count));
        rods.paint(row, this.rodSlots, scene.colouring, scene.blankColour, this.valueColour);
      }
    }
    if (!scene.covered[this.index]) return;
    if (this.by === "entity") this.paintEntities(scene, mesh, time, side);
    else this.paintElements(scene, mesh, time, side);
  }

  /** A quantity on the faces or the vertices: every element at once, from the reader's typed answer. */
  paintElements(scene, mesh, time, side) {
    const { trackId, scale, memberAt } = scene.colouring, found = this.run.onSurface(trackId, time, side), paints = mesh.paints;
    // The same saved or held row as was painted last, on the same scale: nothing to paint again.
    if (mesh.paintedTrack === trackId && mesh.paintedScale === scale && found.status !== "interpolated" && found.status === mesh.paintedStatus && found.row === mesh.paintedRow && found.segment === mesh.paintedSegment) return;
    const given = found.values && found.epoch === mesh.epoch ? found : null, onFaces = this.by === "face";
    const rgbOut = onFaces ? paints.faceRGB : paints.vertexRGB, blankOut = onFaces ? paints.faceBlank : paints.vertexBlank, count = onFaces ? mesh.faceCount : mesh.vertexCount;
    // For a quantity of members, the chosen member's number of each element (memberAt among its `width`).
    if (given) scale.colourAll(given.values, given.width, given.valid, count, rgbOut, blankOut, memberAt);
    else blankOut.fill(1);
    if (!onFaces && mesh.layout === "corners") {
      // A value on vertices is blended across each face: a face with a corner that has none cannot be, and has no value.
      const { faceOffsets, faceVertices } = mesh;
      for (let f = 0; f < mesh.faceCount; f += 1) {
        let blank = 0;
        for (let c = faceOffsets[f]; c < faceOffsets[f + 1]; c += 1) blank |= paints.vertexBlank[faceVertices[c]];
        paints.faceBlank[f] = blank;
      }
    }
    mesh.apply(onFaces ? "face" : "vertex");
    mesh.paintedTrack = trackId;
    mesh.paintedScale = scale;
    mesh.paintedRow = found.row;
    mesh.paintedSegment = found.segment;
    mesh.paintedStatus = found.status;
  }

  /**
   * An entity's quantity: each face of a sheet its entity's value, where the track records it, and otherwise the value of
   * the surface's own entity, where the track records that; no value where neither is. Every entity's value is read at
   * once, typed (RunView.entitiesAt), and each face takes its own from its place among the track's entities, found once
   * for each epoch's mesh: nothing is made for a face at a time.
   */
  paintEntities(scene, mesh, time, side) {
    const { trackId, scale, track, memberAt } = scene.colouring, paints = mesh.paints;
    if (track.population) return this.paintMembers(scene, mesh, time, side);
    if (!paints.slots) {
      const place = new Map((track.entities ?? []).map((id, k) => [id, k])), entities = this.found.faceEntityIds, own = place.get(this.shape.entity_id) ?? -1;
      paints.slots = Int32Array.from({ length: mesh.faceCount }, (_, f) => (entities && place.has(entities[f]) ? place.get(entities[f]) : own));
    }
    const found = scene.colourRow(time, side), { values, valid, width } = found, slots = paints.slots; // read once for the scene
    for (let f = 0; f < mesh.faceCount; f += 1) {
      const k = slots[f];
      paints.faceBlank[f] = values && k >= 0 && valid[k] !== 0 && scale.linear(values[k * width + memberAt], paints.faceRGB, f * 3) ? 0 : 1;
    }
    mesh.apply("face");
    mesh.paintedTrack = null;
  }

  /**
   * A quantity of the population a large sheet's faces are (spatial_sheet.js): face f takes row f's value of the row read
   * (RunView.entitiesAt, every member's at once, typed), where that row is of the epoch of the population the surface's
   * epoch names; no value where it is not. Nothing is looked up for a face, and nothing is made.
   */
  paintMembers(scene, mesh, time, side) {
    const { scale, track, memberAt } = scene.colouring, paints = mesh.paints, found = scene.colourRow(time, side), named = this.found.facePopulation;
    const fits = Boolean(found?.values && named && track.population.id === named.population && found.epoch === named.epoch && found.count === mesh.faceCount);
    const { values, valid, width } = found ?? {};
    for (let f = 0; f < mesh.faceCount; f += 1) paints.faceBlank[f] = fits && valid[f] !== 0 && scale.linear(values[f * width + memberAt], paints.faceRGB, f * 3) ? 0 : 1;
    mesh.apply("face");
    mesh.paintedTrack = null;
  }

  /** What a press on the mesh picks: the face it falls on, as its entity or its member where it is one, else by its epoch and its place. */
  pick(scene, hit, wall = false) {
    const mesh = this.current;
    if (!mesh || !hit?.face) return scene.idOf(this.shape);
    const f = (wall ? mesh.wallFaceOf : mesh.faceOf)[hit.face.a], entity = faceIdOf(this.found, f);
    return entity ? entityId(this.run.id, entity) : faceId(this.run.id, this.domainId, mesh.epoch, f);
  }

  /**
   * Its tone where nothing colours it by value: every epoch's, now and when it is built; and, from the scene's tones
   * (`colours`), its junctions' bands' and their arrows'.
   */
  tint(tone, colours = null) {
    this.tone.copy(tone);
    for (const mesh of this.meshes.values()) mesh.tint(tone);
    if (!colours || !(this.joins.length || this.joining.length)) return;
    this.bandTone.copy(colours.junction ?? colours.context);
    this.wayTone.copy(colours.way ?? colours.mark);
    this.seamTone.copy(colours.simulated); // what the run records' (SpatialScene.toneOf)
    for (const edges of this.edges.values()) edges.tint(this.bandTone, this.wayTone);
    for (const list of this.rods.values()) for (const rods of list) rods.tint(this.seamTone, this.wayTone);
  }

  /** Whether it draws junctions: on its edges (declared, or a large sheet's rows), or by a large sheet's seams. */
  get drawsJunctions() {
    return this.joins.length > 0 || this.joining.length > 0;
  }

  /** A surface has no tessellation of its own to choose: its faces are as they were recorded. A large sheet's seams take a segment's (SeamRods). */
  setView(pixels) {
    this.pixels = pixels;
    let changed = false;
    for (const list of this.rods.values()) for (const rods of list) if (rods.setView(pixels)) changed = true;
    return changed;
  }

  /** The page's theme: its seams' tone. */
  setTheme(dark) {
    const seam = SEAM[dark ? "dark" : "light"];
    this.seamMaterial.color.set(seam.colour);
    this.seamMaterial.opacity = seam.opacity;
  }

  dispose() {
    for (const mesh of this.meshes.values()) mesh.dispose();
    for (const edges of this.edges.values()) edges.dispose();
    for (const list of this.rods.values()) for (const rods of list) rods.dispose();
    if (this.units) for (const unit of Object.values(this.units)) unit.dispose();
    this.empty.dispose();
    this.seamMaterial.dispose();
  }
}
