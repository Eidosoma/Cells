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
import { ringSpacing } from "./spatial_finish.js";
import { toPicture } from "./spatial_forms.js";
import { entityId, faceId } from "./spatial_ids.js";

/** The seams' tone and how strongly they are drawn, in each theme: a thin line a little darker than any face. */
const SEAM = { light: { colour: "#1f262d", opacity: 0.55 }, dark: { colour: "#020405", opacity: 0.7 } };

/** What joins what in an epoch, cut into triangles: its corners' indices, three for each triangle. Held for each epoch's faces. */
const CUTS = new WeakMap();

/** A face's own normal by Newell's rule (the sum over its edges), unnormalized, from the vertices' places; into `out`. */
function faceNormal(faceOffsets, faceVertices, vertices, f, out) {
  let nx = 0, ny = 0, nz = 0;
  const start = faceOffsets[f], end = faceOffsets[f + 1];
  for (let c = start; c < end; c += 1) {
    const a = faceVertices[c] * 3, b = faceVertices[c + 1 < end ? c + 1 : start] * 3;
    nx += (vertices[a + 1] - vertices[b + 1]) * (vertices[a + 2] + vertices[b + 2]);
    ny += (vertices[a + 2] - vertices[b + 2]) * (vertices[a] + vertices[b]);
    nz += (vertices[a] - vertices[b]) * (vertices[a + 1] + vertices[b + 1]);
  }
  out[0] = nx;
  out[1] = ny;
  out[2] = nz;
  return out;
}

/**
 * An epoch's faces cut into triangles, by their corners (a corner is a face's place in faceVertices): a triangle as it
 * is; a polygon in its own plane, by ear cutting, which takes a face that is not convex as it is. A face that is not a
 * polygon (its corners in one line) gives fewer triangles, or none. Made once for each epoch's faces and held.
 */
export function cutFaces(faceOffsets, faceVertices, vertices) {
  const held = CUTS.get(faceVertices);
  if (held) return held;
  const faces = faceOffsets.length - 1, out = [], normal = [0, 0, 0], u = [0, 0, 0], v = [0, 0, 0];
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
    const contour = [];
    for (let c = 0; c < n; c += 1) {
      const p = faceVertices[start + c] * 3;
      contour.push(new T.Vector2(vertices[p] * u[0] + vertices[p + 1] * u[1] + vertices[p + 2] * u[2], vertices[p] * v[0] + vertices[p + 1] * v[1] + vertices[p + 2] * v[2]));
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
 */
export class EpochMesh {
  constructor(found, { layout, seams, scale, tone }) {
    const { faceOffsets, faceVertices, vertices } = found;
    this.epoch = found.epoch;
    this.faceCount = found.faceCount;
    this.vertexCount = found.vertexCount;
    this.faceOffsets = faceOffsets;
    this.faceVertices = faceVertices;
    this.layout = layout;
    this.scale = scale;
    const corners = faceVertices.length, per = layout === "regions" ? 4 : 1, count = corners * per;
    this.count = count;
    // Each vertex of the mesh: the face it lies on, for picking.
    this.faceOf = new Uint32Array(count);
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
    this.position = new Float32Array(count * 3);
    this.normal = new Float32Array(count * 3);
    this.colour = new Float32Array(count * 3);
    this.look = new Float32Array(count * 4);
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
    for (let k = 0; k < count; k += 1) tone.toArray(this.colour, k * 3);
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

  /** The triangles of the mesh, by its vertices: the faces' cut ("corners"), or two for each corner's region ("regions"). */
  indices(found) {
    const corners = this.faceVertices.length, large = this.count > 65535;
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
    const { faceOffsets, faceVertices, position, centre, scale } = this, per = this.layout === "regions" ? 4 : 1, masked = valid ?? null;
    const cx = centre[0], cy = centre[1], cz = centre[2], corners = faceVertices.length, step = per * 3;
    // Every corner's place, in one pass.
    for (let c = 0, g = 0; c < corners; c += 1, g += step) {
      const p = faceVertices[c] * 3;
      position[g] = (vertices[p] - cx) * scale;
      position[g + 1] = (vertices[p + 1] - cy) * scale;
      position[g + 2] = (vertices[p + 2] - cz) * scale;
    }
    // A face with a corner not given at the time folded to one point; the regions of the others' corners.
    if (masked !== null || per === 4) {
      for (let f = 0, faces = this.faceCount; f < faces; f += 1) {
        const start = faceOffsets[f], end = faceOffsets[f + 1];
        let given = true;
        if (masked !== null) for (let c = start; c < end && given; c += 1) given = masked[faceVertices[c]] !== 0;
        if (!given) position.fill(0, start * step, end * step);
        else if (per === 4) this.regions(vertices, start, end);
      }
    }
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
    lx = (lx - cx) * scale;
    hx = (hx - cx) * scale;
    ly = (ly - cy) * scale;
    hy = (hy - cy) * scale;
    lz = (lz - cz) * scale;
    hz = (hz - cz) * scale;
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
    const sphere = this.geometry.boundingSphere;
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
   * x (or y) turned into the face's plane, at a spacing from the faces' own size.
   */
  dress(vertices, valid) {
    const { faceOffsets, faceVertices, position, normal, look, scale } = this, per = this.layout === "regions" ? 4 : 1;
    const n = [0, 0, 0], d = [0, 0, 0];
    let sizes = 0, counted = 0;
    for (let f = 0; f < this.faceCount; f += 1) {
      let given = true;
      if (valid) for (let c = faceOffsets[f]; c < faceOffsets[f + 1] && given; c += 1) given = valid[faceVertices[c]] !== 0;
      if (given) faceNormal(faceOffsets, faceVertices, vertices, f, n);
      else n.fill(0); // a masked place is never read
      const length = Math.hypot(n[0], n[1], n[2]);
      if (length > 0) {
        sizes += Math.sqrt(length / 2); // the square root of its area
        counted += 1;
      }
      const nx = length > 0 ? n[0] / length : 0, ny = length > 0 ? n[1] / length : 0, nz = length > 0 ? n[2] / length : 1;
      // The frame's x in the face's plane, or its y where x stands nearly across it.
      d[0] = 1 - nx * nx;
      d[1] = -nx * ny;
      d[2] = -nx * nz;
      if (Math.hypot(d[0], d[1], d[2]) < 0.3) {
        d[0] = -ny * nx;
        d[1] = 1 - ny * ny;
        d[2] = -ny * nz;
      }
      const across = Math.hypot(d[0], d[1], d[2]) || 1;
      for (let c = faceOffsets[f] * per; c < faceOffsets[f + 1] * per; c += 1) {
        normal[c * 3] = nx;
        normal[c * 3 + 1] = ny;
        normal[c * 3 + 2] = nz;
        look[c * 4] = (position[c * 3] * d[0] + position[c * 3 + 1] * d[1] + position[c * 3 + 2] * d[2]) / across;
      }
    }
    const spacing = ringSpacing(counted ? (0.5 * sizes * scale) / counted : 0);
    for (let c = 0; c < this.count; c += 1) {
      look[c * 4 + 1] = 0; // the coordinate is the vertex's own: a mesh's vertices are not those of a unit form
      look[c * 4 + 2] = 0;
      look[c * 4 + 3] = spacing;
    }
    this.spacing = spacing;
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
  }

  /** Its tone where nothing colours it by value, every vertex's. */
  tint(tone) {
    for (let g = 0; g < this.count; g += 1) tone.toArray(this.colour, g * 3);
    this.geometry.attributes.color.needsUpdate = true;
    this.paintedTrack = null; // painted by value again at the next time
  }

  dispose() {
    this.geometry.dispose();
    this.seams?.dispose();
  }
}

/**
 * A surface shape's drawing (spatial_kinds.js, SurfaceKind): one mesh, whose geometry is the epoch's in force at the time,
 * with the seams of a sheet's faces as its child. `index` is the shape's place in its scene's list.
 */
export class SurfaceDrawing {
  constructor(shape, index, { finish, scale, run, see = false }) {
    this.shape = shape;
    this.index = index;
    this.finish = finish;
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
    // Whether its faces' seams are drawn in some epoch: where its faces are entities, as a sheet's cells are.
    const domain = (run.view?.domains ?? []).find((item) => item.domain_id === shape.domain_id);
    this.seamed = (domain?.epochs ?? []).some((epoch) => Array.isArray(epoch.face_entity_ids));
  }

  /**
   * Its mesh, in the scene's material for its finish, open and flat-shaded, and the seams' lines as the mesh's child. How
   * it is laid out and coloured follows the quantity that colours the scene, which a scene keeps for its whole life.
   */
  make(scene) {
    const track = scene.colouring && scene.covered[this.index] ? scene.colouring.track : null;
    this.by = track ? track.axis : null; // "face", "vertex", "entity", or null where nothing colours it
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
    let mesh = this.meshes.get(found.epoch);
    if (!mesh) this.meshes.set(found.epoch, (mesh = new EpochMesh(found, { layout: this.layout, seams: Boolean(found.faceEntityIds), scale: this.scale, tone: this.tone })));
    else if (found.status !== "static") mesh.write(found.vertices, found.valid);
    this.current = mesh;
    return true;
  }

  /** In the picture at the time: the epoch's mesh, about the frame's place, turned as the frame is. */
  place(scene, origin) {
    const mesh = this.current, i = this.index;
    if (!mesh || !scene.shown[i]) {
      this.mesh.visible = false;
      return;
    }
    if (this.mesh.geometry !== mesh.geometry) {
      this.mesh.geometry = mesh.geometry;
      if (this.mesh.userData.back) this.mesh.userData.back.geometry = mesh.geometry;
      this.seams.geometry = mesh.seams ?? this.empty;
      this.seams.visible = Boolean(mesh.seams);
    }
    const frame = scene.frameAt[i], c = mesh.centre, q = frame.orientation;
    toPicture(frame, c[0], c[1], c[2], origin, this.scale, this.mesh.position);
    this.mesh.quaternion.set(q[0], q[1], q[2], q[3]);
    this.mesh.visible = true;
  }

  /** Colour it by the quantity that colours the scene, at the time (the reader's answer is read here, as the card reads it). */
  paint(scene, time, side) {
    const mesh = this.current;
    if (!mesh) return;
    if (this.by === "entity") this.paintEntities(scene, mesh, time, side);
    else this.paintElements(scene, mesh, time, side);
  }

  /** A quantity on the faces or the vertices: every element at once, from the reader's typed answer. */
  paintElements(scene, mesh, time, side) {
    const { trackId, scale } = scene.colouring, found = this.run.onSurface(trackId, time, side), paints = mesh.paints;
    // The same saved or held row as was painted last, on the same scale: nothing to paint again.
    if (mesh.paintedTrack === trackId && mesh.paintedScale === scale && found.status !== "interpolated" && found.status === mesh.paintedStatus && found.row === mesh.paintedRow && found.segment === mesh.paintedSegment) return;
    const given = found.values && found.epoch === mesh.epoch ? found : null, onFaces = this.by === "face";
    const rgbOut = onFaces ? paints.faceRGB : paints.vertexRGB, blankOut = onFaces ? paints.faceBlank : paints.vertexBlank, count = onFaces ? mesh.faceCount : mesh.vertexCount;
    if (given) scale.colourAll(given.values, given.width, given.valid, count, rgbOut, blankOut);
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
    const { trackId, scale, track } = scene.colouring, paints = mesh.paints;
    if (!paints.slots) {
      const place = new Map(track.entities.map((id, k) => [id, k])), entities = this.found.faceEntityIds, own = place.get(this.shape.entity_id) ?? -1;
      paints.slots = Int32Array.from({ length: mesh.faceCount }, (_, f) => (entities && place.has(entities[f]) ? place.get(entities[f]) : own));
    }
    const found = this.run.entitiesAt(trackId, time, side), { values, valid, width } = found, slots = paints.slots;
    for (let f = 0; f < mesh.faceCount; f += 1) {
      const k = slots[f];
      paints.faceBlank[f] = values && k >= 0 && valid[k] !== 0 && scale.linear(values[k * width], paints.faceRGB, f * 3) ? 0 : 1;
    }
    mesh.apply("face");
    mesh.paintedTrack = null;
  }

  /** What a press on the mesh picks: the face it falls on, as its entity where it is one, else by its epoch and its place. */
  pick(scene, hit) {
    const mesh = this.current;
    if (!mesh || !hit?.face) return scene.idOf(this.shape);
    const f = mesh.faceOf[hit.face.a], entity = this.found.faceEntityIds?.[f];
    return entity ? entityId(this.run.id, entity) : faceId(this.run.id, this.domainId, mesh.epoch, f);
  }

  /** Its tone where nothing colours it by value: every epoch's, now and when it is built. */
  tint(tone) {
    this.tone.copy(tone);
    for (const mesh of this.meshes.values()) mesh.tint(tone);
  }

  /** A surface has no tessellation of its own to choose: its faces are as they were recorded. */
  setView() {
    return false;
  }

  /** The page's theme: its seams' tone. */
  setTheme(dark) {
    const seam = SEAM[dark ? "dark" : "light"];
    this.seamMaterial.color.set(seam.colour);
    this.seamMaterial.opacity = seam.opacity;
  }

  dispose() {
    for (const mesh of this.meshes.values()) mesh.dispose();
    this.empty.dispose();
    this.seamMaterial.dispose();
  }
}
