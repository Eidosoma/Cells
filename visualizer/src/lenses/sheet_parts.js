// The sheet of cells round the cell the Scope view opens on (its stop "Tissue"): the sheet Cells simulates, drawn as a living layer. Each cell is
// a clear body with a swollen top, in which the nucleus and the organelles of the species' own cell are seen; the finished cell stands in the
// middle as it was left, open at its cut, and its neighbours are open at the same height. Past the sheet the layer goes on as paler cells with nothing
// in them.
//
// What stands for something is bound to its part of the map: the sheet with its junctions, the cell that leaves and the one that comes, and the patch
// drawn as edges and corners, the way the vertex model sees it. The picture's own choices are the cells' uneven outlines, how far their tops
// swell, which organelles are seen in them and how they are turned, and the cells beyond (the level's own note says so on its card). What stands where, how
// large it is and how clear is the same at every quality level; those above Standard dress it (sheet_levels.js).
//
// How 127 cells are drawn cheaply: all cells of a kind are one mesh. The clear ones are two: a cup, the far side of each cell (its floor and the
// walls behind), solid; and over it a skin, the near side, seen through. A line of sight meets one skin before it meets a cup and no more, whichever
// way the sheet is turned, so nothing has to be sorted. What the cells hold is one mesh for each kind.
//
// Where the sheet lies, how large it is, its names and what a press meets are there from the start (`new Sheet`). What is drawn is made after
// the page's first picture, in pieces (`making`), and comes in two steps as the camera leaves the cell (`stand`): the shells with the layer round
// them, and once the finished cell gives way, what stands in the cells.

import * as THREE from "../three.js";
import { packing, polygonOutline } from "./shapes.js";
import { CUT } from "./cell_layout.js";
import { seeded, instanced, along, turnY } from "./parts/geometry.js";
import { GRAIN, cellsMesh, chance, cornersOf, finishedCell, halfOf, heightsOf, insidesOf, merged, outlineOf, pegsOf, rimsOf, sidesOf, smooth, whole } from "./sheet_shapes.js";

/** How much a unit of a clear cell's inside hides of what lies behind it (`hold`: how much less, of a part that has a colour of its own to be told by), how bright it is itself at its top, and how much of that is lost by a unit of depth. */
const INSIDE = { thick: 0.045, bright: 1.12, fall: 0.03, hold: 0.92 };
/** The near side of a clear cell: how much it hides seen straight on, how much more seen aslant, how much the glint of a light on it does, and how much of its own colour shows where it rounds down to the seam with a neighbour: the membrane, seen along itself. */
const NEAR = { body: 0.055, edge: 0.5, glint: 2, rim: 1.5 };
/** While at least so much of the finished cell is there, contact shade draws it a second time (`solid`, core/passes.js): what stands in the sheet's cells comes after, and its own shapes in the middle within the next bit of its going (`SOON`). */
const GIVEN = 0.7, SOON = 0.15;

// ------------------------------------------------------------ surfaces

/** A material's shader with `more` after what it has already, told from others by `key`. */
function chained(material, key, more) {
  const before = material.onBeforeCompile, own = material.customProgramCacheKey.call(material);
  material.onBeforeCompile = (shader, renderer) => (before.call(material, shader, renderer), more(shader));
  material.customProgramCacheKey = () => `${own}|${key}`;
  return material;
}

/** three.js's last step without its rule that a surface solid when its shader was made is solid for good: these come and go with the camera. */
export const ANY_OPACITY = THREE.ShaderChunk.opaque_fragment.replace("#ifdef OPAQUE", "#if 0");
/** So that a part of the sheet that fades is drawn by the one shader it has at rest, and a solid one seen from both sides not twice as it fades. */
function comesAndGoes(material) {
  if (material.userData.base > 0.9) material.forceSinglePass = true;
  return chained(material, "any-opacity", (shader) => { shader.fragmentShader = shader.fragmentShader.replace("#include <opaque_fragment>", ANY_OPACITY); });
}

/** Which way the sides of a cell face, in pairs: a square's, or a hexagon's. */
const AXES = { 4: ["vec2(1.0, 0.0)", "vec2(0.0, 1.0)"], 6: ["vec2(1.0, 0.0)", "vec2(0.5, 0.8660254)", "vec2(-0.5, 0.8660254)"] };

/**
 * What stands in a clear cell, seen through as much of the cell as lies between it and the eye. That way is worked out, not drawn: a cell
 * is a prism, and the way out of a prism along a line of sight is the shortest of those to its sides and its lid. `cellAt` says where
 * each point's own cell stands. `colour` is the cell's own, whatever that says at the time. `shaded`: several shades of one colour in one mesh,
 * each point lighter (above nothing) or darker than the colour, as `shade` has it for a whole material (cell_dress.js).
 */
function seenIn(material, { sides, half, lid, colour }, { shaded = false, hold = 0 } = {}) {
  const uniforms = { uInColour: { value: colour }, uInRoom: { value: new THREE.Vector2(half, lid) }, uInside: { value: new THREE.Vector3(INSIDE.thick * (1 - hold), INSIDE.bright, INSIDE.fall) } };
  material.userData.inside = uniforms;
  return chained(material, `in-cell-${sides}${shaded ? "-shaded" : ""}`, (shader) => {
    Object.assign(shader.uniforms, uniforms);
    if (shaded) {
      shader.vertexShader = shader.vertexShader.replace("#include <common>", "attribute float shadeAt;\nvarying float vShadeAt;\n#include <common>").replace("#include <begin_vertex>", "vShadeAt = shadeAt;\n#include <begin_vertex>");
      shader.fragmentShader = shader.fragmentShader.replace("#include <common>", "varying float vShadeAt;\n#include <common>").replace("#include <color_fragment>", "#include <color_fragment>\ndiffuseColor.rgb = mix(diffuseColor.rgb, vec3(step(0.0, vShadeAt)), abs(vShadeAt));");
    }
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nattribute vec3 cellAt;\nvarying vec3 vInCell;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvec3 inSheet = position;\n#ifdef USE_INSTANCING\ninSheet = (instanceMatrix * vec4(position, 1.0)).xyz;\n#endif\nvInCell = inSheet - cellAt;");
    // IN_SUN is Film's (sheet_levels.js): how far the light came through the cell to here, bright where it enters, deeper in colour where it has gone far.
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", /* glsl */ `#include <common>
varying vec3 vInCell; uniform vec3 uInColour; uniform vec2 uInRoom; uniform vec3 uInside;
#ifdef IN_SUN
uniform vec3 uSunFrame;
#endif
float wayOut(vec3 at, vec3 eye) {
  float way = max(0.0, uInRoom.y - at.y) / max(eye.y, 0.02), s, p;
  ${AXES[sides].map((axis) => `s = dot(eye.xz, ${axis}); p = dot(at.xz, ${axis}); way = min(way, max(0.0, uInRoom.x - sign(s) * p) / max(abs(s), 0.02));`).join("\n  ")}
  return way;
}`)
      .replace("#include <opaque_fragment>", /* glsl */ `vec3 inEye = normalize((vec4(vViewPosition, 0.0) * viewMatrix).xyz);
float inWay = wayOut(vInCell, inEye);
vec3 inLight = uInColour * uInside.y * exp(-uInside.z * max(0.0, uInRoom.y - vInCell.y));
#ifdef IN_SUN
float inSun = exp(-0.26 * wayOut(vInCell + 0.5 * inWay * inEye, uSunFrame));
inLight = uInColour * uInside.y * mix(vec3(0.36, 0.5, 0.56), vec3(1.6, 1.5, 1.36), inSun);
outgoingLight *= mix(0.74, 1.25, inSun);
#endif
outgoingLight = mix(inLight, outgoingLight, exp(-uInside.x * inWay));
#include <opaque_fragment>`);
  });
}

/** The near side of a clear cell: little to see straight on, more aslant, and the whole of a light's glint on it, however clear it is. `onIt` is light that lies on it and hides nothing (sheet_levels.js). */
function glassy(material) {
  return chained(material, "near-side", (shader) => {
    shader.uniforms.uNear = { value: new THREE.Vector4(NEAR.body, NEAR.edge, NEAR.glint, NEAR.rim) };
    shader.fragmentShader = shader.fragmentShader.replace("#include <common>", "#include <common>\nuniform vec4 uNear;").replace("#include <opaque_fragment>", /* glsl */ `float aslant = pow(1.0 - clamp(abs(dot(normalize(vViewPosition), normal)), 0.0, 1.0), 2.2);
vec3 glint = reflectedLight.directSpecular + reflectedLight.indirectSpecular;
float atSeam = clamp(1.0 - vColor.r - 0.04, 0.0, 1.0);
vec3 onIt = vec3(0.0);
diffuseColor.a = opacity * clamp(uNear.x + uNear.y * aslant + uNear.w * atSeam + uNear.z * max(glint.r, max(glint.g, glint.b)), 0.0, 1.0);
#include <opaque_fragment>`).replace("#include <premultiplied_alpha_fragment>", "gl_FragColor.rgb = gl_FragColor.rgb * gl_FragColor.a + onIt * opacity;");
  });
}

/** A mesh that no press asks: presses meet the plain blocks (`press`), not every triangle. */
const unpressed = (mesh, order) => Object.assign(mesh, { renderOrder: order, raycast() {} });

// ------------------------------------------------------------ the sheet

/**
 * A sheet of the species' own cells, in the cell's frame. Of `ctx` it asks what every builder of the cell does (cell_dress.js, `cellContext`).
 *   rings, height, sides   how many rings lie round the middle cell, how tall a cell is, how many sides it has: squares for four, else sixes
 *   beyond                 how far the layer goes on, as the species' file has it ([ring, ...] pairs: the farthest ring is read)
 *   notes                  what the sheet stands for, in the species' words
 *   parts, frame           what the species' own cell holds and the frame it is built in
 *   finished               the finished cell, as `finishedCell` (sheet_shapes.js) asks for it, or null
 */
export class Sheet {
  constructor(ctx, { rings, height, beyond, notes, sides = 6, frame, parts = {}, finished = null }) {
    const pack = packing(sides), four = pack.sides === 4, heights = heightsOf(height), outer = Math.max(...(beyond?.length ? beyond : [[rings + 5]]).map(([ring]) => ring)) + 1;
    Object.assign(this, { ctx, pack, rings, height, heights, frame, parts, finished, outer, notes: notes || [], sides: pack.sides, made: false, drawn: false, ready: false, pieces: null, cells: new Map(), inner: [], copy: [], veil: null, standing: "" });
    // How wide the sheet is; how much wider seen from corner to corner (squares); how far the paler cells reach, and how far of that is seen (the ring round it at the larger scales reads it).
    this.extent = pack.pitch * (rings * 2 + 1);
    this.spread = four ? 1.24 : 1;
    this.far = pack.pitch * (outer - 0.4) * (four ? 1.02 : 0.9);
    this.reach = 0.875 * this.far;
    // The room the key light's pictures hold (sheet_levels.js).
    this.room = { side: pack.pitch * (rings + 0.6), base: heights.base, top: height * 2 };

    const cells = pack.cells(rings), held = new Set(cells.map(({ q, r }) => `${q},${r}`));
    this.has = ({ q, r }) => held.has(`${q},${r}`);
    // Which cells show replacement and mechanics: fixed places in a sheet large enough to hold them.
    const same = (a, b) => a.q === b.q && a.r === b.r, inPatch = (cell) => rings >= 4 && (four ? cell.q : cell.q + cell.r / 2) < -2.4 && cell.r < 0;
    const [leaving, arriving] = [{ q: 3, r: -1 }, { q: -2, r: 3 }];
    this.moved = this.has(leaving) && this.has(arriving) ? [leaving, arriving] : [];
    this.away = (cell) => this.moved.some((one) => same(one, cell));
    this.all = cells;
    this.patch = cells.filter(inPatch);
    this.opened = cells.filter((cell) => pack.ring(cell) <= 1);
    this.closed = cells.filter((cell) => !this.away(cell) && !inPatch(cell) && pack.ring(cell) > 1);

    // The parts of the map, where their names stand, and what a press on them meets: plain blocks, drawn by nothing.
    const block = new THREE.CylinderGeometry(pack.radius * 0.955, pack.radius * 0.955, height, pack.sides);
    if (four) block.rotateY(Math.PI / 4);
    const press = (part, list, y = 0) => part.add(instanced(block, part.proxyMaterial(), list.map((cell) => ({ position: pack.centre(cell).setY(y) }))));
    this.sheet = ctx.part("sheet", new THREE.Vector3(40, height / 2 + 6, -58));
    press(this.sheet, [...this.closed, ...this.opened]);
    if (this.moved.length) {
      this.replacement = ctx.part("replacement", pack.centre(leaving).setY(height * 2.1));
      this.lifts = [height * 1.25, height * 0.55]; // one cell lifted out, one newcomer coming in
      this.moved.forEach((cell, k) => press(this.replacement, [cell], this.lifts[k]));
    }
    if (this.patch.length) {
      const middle = this.patch.reduce((sum, cell) => sum.add(pack.centre(cell)), new THREE.Vector3()).multiplyScalar(1 / this.patch.length);
      this.mechanics = ctx.part("mechanics", middle.add(new THREE.Vector3(-8, height / 2 + 7, -10)));
      press(this.mechanics, this.patch);
    }
  }

  /** A cell as it stands in the sheet: its corners, its middle, its sides, and its outline by as many points as asked for. `alone`: lifted out, with no neighbour. */
  cell(cell, { alone = false, beyond = false } = {}) {
    const key = `${cell.q},${cell.r}${alone ? " alone" : ""}`, { pack, cells } = this;
    if (cells.has(key)) return cells.get(key);
    const corners = cornersOf(pack, cell), at = pack.centre(cell), sides = sidesOf(corners, at), steps = [...pack.links, ...pack.links.map(([q, r]) => [-q, -r])];
    // Which neighbour stands against each side: the one it faces.
    const against = sides.map(({ nx, nz }) => {
      if (alone || beyond) return beyond ? 1 : 0;
      const facing = ([q, r]) => pack.centre({ q, r }).dot({ x: nx, y: 0, z: nz }), [q, r] = steps.reduce((best, step) => (facing(step) > facing(best) ? step : best));
      const next = { q: cell.q + q, r: cell.r + r };
      return this.has(next) && !this.away(next) ? 1 : 0;
    });
    const found = { cell, at, corners, sides, outline: (around) => outlineOf(sides, against, around), tone: beyond ? 0.94 + 0.12 * chance(at.x, at.z, 9) : (this.tones ??= this.tonesOf()).get(`${cell.q},${cell.r}`) };
    cells.set(key, found);
    return found;
  }

  /** How light each cell of the sheet is: no two quite alike. */
  tonesOf() {
    const random = seeded(11);
    return new Map(this.all.map(({ q, r }) => [`${q},${r}`, 0.93 + random() * 0.12]));
  }

  // ------------------------------------------------------------ what is drawn, a piece at a time

  /** All that is still to be drawn, at once. */
  finish() {
    whole((this.pieces ??= this.making()));
  }

  /** All that is drawn, in pieces: first the shells, the junctions, the cells that move, the patch and the layer beyond; then what stands in the cells. */
  *making() {
    if (this.made) return;
    // The colour the cells have at the time is that of the sheet's own material.
    this.colour = this.sheet.material({ hue: "bioCell" }).color;
    yield* this.shells();
    yield* this.junctions();
    yield* this.moving();
    yield* this.edges();
    yield* this.layer();
    yield* this.insides();
    yield* this.middle();
    for (const part of [this.sheet, this.replacement, this.mechanics]) part?.materials?.filter((material) => material.isMeshStandardMaterial).forEach(comesAndGoes);
    this.made = true;
  }

  /** A mesh whose shape is made anew in each grain: `shape(grain)` gives its pieces (sheet_levels.js asks for the finer ones). */
  *mesh(shape, material, order, wear) {
    const geometry = yield* shape(GRAIN.standard);
    geometry.userData.grain = (level) => shape(GRAIN[level]);
    if (wear) material.userData.wear = wear;
    return unpressed(new THREE.Mesh(geometry, material), order);
  }

  /** The surfaces of some cells as one mesh of a kind (`ringsOf`, sheet_shapes.js). */
  *surface(cells, kind, material, order, wear) {
    material.vertexColors = true;
    const placed = kind === "cup" || kind === "bowl";
    return yield* this.mesh((grain) => cellsMesh(cells, kind, { around: placed ? grain.cup : grain.cell.around, top: grain.cell.top }, this.heights, { placed }), material, order, wear);
  }

  /** The room of a clear cell up to `lid`, as what stands in it is seen (`seenIn`). */
  within(lid) {
    return { sides: this.pack.sides, half: halfOf(this.pack), lid, colour: this.colour };
  }

  // While the sheet fades all of it is seen through and nothing hides what lies behind it: then the order things are drawn in says what stands in what.
  /** The far side of some clear cells, seen from inside. */
  cup(part, cells, { kind = "cup", lid = this.heights.lid, ...more } = {}) {
    return this.surface(cells, kind, seenIn(part.material({ hue: "bioCell", side: THREE.BackSide, roughness: 0.6, rim: 0, shade: -0.04, contact: false, ...more }), this.within(lid)), 1, "far");
  }

  /** And their near side. */
  skin(part, cells, more = {}, order = 6) {
    const material = glassy(part.material({ hue: "bioCell", opacity: 0.98, roughness: 0.24, rim: 0.2, depthWrite: false, ...more }));
    material.premultipliedAlpha = true;
    return this.surface(cells, "skin", material, order, "near");
  }

  *shells() {
    const { ctx, sheet, pack } = this, closed = this.closed.map((cell) => this.cell(cell)), opened = this.opened.map((cell) => this.cell(cell));
    yield;
    sheet.add(yield* this.cup(sheet, closed));
    yield;
    sheet.add(yield* this.skin(sheet, closed));
    yield;
    sheet.add(yield* this.cup(sheet, opened, { kind: "bowl", lid: CUT + 0.1, side: THREE.DoubleSide }));
    sheet.add(yield* this.mesh(function* (grain) { return rimsOf(opened, grain.rim); }, sheet.material({ hue: "bioMembrane", roughness: 0.35, contact: false }), 3, "body"));
    yield;
    // The ring round the cell this view opens on, so that the way out keeps its place.
    const ring = polygonOutline(pack.sides, pack.pitch / 2 - 0.05, 2.2, 0).ring(0, CUT + 0.6, 10, 2);
    ctx.illustrate(Object.assign(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(ring, true, "centripetal"), pack.sides * 14, 0.4, 6, true), ctx.neutral({ opacity: 0.9, colour: "fg" })), { renderOrder: 7 }));
  }

  /** The junctions that couple the sheet: a short bridge over the seam between two neighbours, in the colour the cell's own junction has. */
  *junctions() {
    const { pack, sheet, heights } = this, bridges = [];
    for (const cell of this.all) {
      for (const [dq, dr] of pack.links) {
        const other = { q: cell.q + dq, r: cell.r + dr };
        if (!this.has(other) || this.away(cell) || this.away(other)) continue;
        const { at, corners } = this.cell(cell), way = pack.centre(other).sub(at).normalize(), low = pack.ring(cell) <= 1 || pack.ring(other) <= 1, lean = ({ nx, nz }) => nx * way.x + nz * way.z;
        const side = sidesOf(corners, at, 0).reduce((best, one) => (lean(one) > lean(best) ? one : best));
        bridges.push({ position: at.clone().addScaledVector(way, side.far / Math.max(0.5, lean(side))).setY(low ? CUT + 0.1 : heights.shoulder + 1.35), turn: along(new THREE.Vector3(side.nx, 0, side.nz)) });
      }
    }
    yield;
    const links = instanced(pegsOf(GRAIN.standard.pegs), sheet.material({ hue: "bioProtein", shade: -0.08, roughness: 0.4, contact: false }), bridges);
    links.geometry.userData.grain = function* (level) { return pegsOf(GRAIN[level].pegs); };
    links.material.userData.wear = "body";
    sheet.add(unpressed(links, 0));
    yield;
  }

  /** Replacement: the cell that leaves, clearer, and the newcomer, paler, each over its dashed line. */
  *moving() {
    const { ctx, pack, height, replacement } = this;
    this.groups = [];
    for (const [k, cell] of this.moved.entries()) {
      const clear = k === 0, group = new THREE.Group(), alone = [{ ...this.cell(cell, { alone: true }), at: new THREE.Vector3() }];
      group.position.copy(pack.centre(cell)).y = this.lifts[k];
      group.add(yield* this.cup(replacement, alone, clear ? { opacity: 0.45, depthWrite: false } : { shade: 0.3 }), yield* this.skin(replacement, alone, clear ? {} : { shade: 0.25 }, 8));
      replacement.add(group);
      this.groups.push(group);
      const [low, high] = [-height / 2, height * 2.4].map((y) => pack.centre(cell).setY(y)), line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([low, high]), ctx.neutralLine({ opacity: 0.6, colour: "fg", dashed: true }));
      line.computeLineDistances();
      ctx.illustrate(line);
      yield;
    }
  }

  /** Mechanics: a patch drawn as its edges and corners, the way the vertex model sees it: two meshes for all of them, over cells that are clear and empty. */
  *edges() {
    const { mechanics, patch } = this;
    if (!patch.length) return;
    const cells = patch.map((cell) => this.cell(cell)), y = this.heights.top + 0.2, name = (at) => `${at.x.toFixed(1)},${at.z.toFixed(1)}`, edges = new Map(), knots = new Map();
    mechanics.add(unpressed(new THREE.Mesh(yield* cellsMesh(cells, "slab", { around: 24, top: [] }, this.heights), mechanics.material({ hue: "bioCell", opacity: 0.6, shade: 0.28, depthWrite: false })), 0));
    for (const { corners } of cells) {
      corners.forEach((from, index) => {
        const [a, b] = [from, corners[(index + 1) % corners.length]].map((at) => at.clone().setY(y));
        knots.set(name(a), { position: a });
        edges.set([name(a), name(b)].sort().join("|"), new THREE.Matrix4().compose(a.clone().add(b).multiplyScalar(0.5), along(b.clone().sub(a)), new THREE.Vector3(1, a.distanceTo(b), 1)));
      });
    }
    const material = mechanics.material({ hue: "bioCell", shade: -0.3 }), rods = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.5, 0.5, 1, 6, 1, true), material, edges.size);
    material.userData.wear = "edge";
    [...edges.values()].forEach((matrix, index) => rods.setMatrixAt(index, matrix));
    mechanics.add(unpressed(rods, 0), unpressed(instanced(new THREE.SphereGeometry(0.95, 6, 4), material, [...knots.values()]), 0));
    yield;
  }

  /** The layer round the sheet, scenery: cells with nothing in them that fade with distance, on a floor of their own; and between a plant's cells their walls. */
  *layer() {
    const { ctx, pack, rings, heights, far } = this, four = pack.sides === 4;
    if (this.parts.wall) yield* this.walls();
    const near = pack.pitch * (rings + 0.5) * (four ? 1.06 : 0.9), alpha = (x, z) => 0.55 * (1 - smooth(near, far, Math.hypot(x, z))) ** 1.15;
    const others = pack.cells(this.outer).filter((cell) => pack.ring(cell) > rings && pack.centre(cell).length() < far).map((cell) => this.cell(cell, { beyond: true }));
    // What the layer stands on, seen where a cell is missing and in the seams.
    const round = Array.from({ length: 48 }, (_, k) => { const [x, z] = [Math.cos((k * Math.PI) / 24), Math.sin((k * Math.PI) / 24)]; return { x: x * far, z: z * far, nx: x, nz: z, held: 0, far }; });
    const down = heights.base - 0.3, light = 0.5, ground = { at: new THREE.Vector3(), outline: round, drawn: { rings: [0.4, 0.75, 1].map((share) => [share, down, 1e-6, () => light]), middle: [down, light] } };
    const material = ctx.neutral({ opacity: 1, natural: "bioCell", depthWrite: false, contact: false });
    Object.assign(material, { vertexColors: true, roughness: 0.42 });
    const mesh = yield* this.mesh((grain) => cellsMesh(others, "shell", grain.beyond, heights, { ground, alpha }), material, -2, "beyond");
    // Its nearest surface alone is seen, however pale it is: it is drawn into the depth first, in no colour.
    this.veil = Object.assign(new THREE.Mesh(mesh.geometry, new THREE.MeshBasicMaterial({ colorWrite: false })), { renderOrder: -3 });
    Object.assign(this.veil.material.userData, { noContact: true, veil: true });
    ctx.illustrate(this.veil);
    ctx.illustrate(mesh);
    yield;
  }

  /** A plant's cells stand wall to wall: the wall between them, pale and clear, as high as the cells beside it. */
  *walls() {
    const { ctx, pack, heights } = this, drawn = new Map(), patch = new Set(this.patch), name = (at) => `${at.x.toFixed(1)},${at.z.toFixed(1)}`;
    for (const cell of this.all.filter((one) => !patch.has(one))) {
      const { corners } = this.cell(cell);
      corners.forEach((a, index) => {
        const b = corners[(index + 1) % corners.length], key = [name(a), name(b)].sort().join("|");
        drawn.set(key, { a, b, low: pack.ring(cell) <= 1 || drawn.get(key)?.low });
      });
    }
    yield;
    const geometry = merged([...drawn.values()].map(({ a, b, low }) => {
      const high = (low ? CUT + 0.35 : heights.shoulder + 1) - heights.base;
      return new THREE.BoxGeometry(a.distanceTo(b) + 0.2, high, 0.6).rotateY(-Math.atan2(b.z - a.z, b.x - a.x)).translate((a.x + b.x) / 2, heights.base + high / 2, (a.z + b.z) / 2);
    }));
    geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(geometry.attributes.position.count * 3).fill(2.1), 3));
    const material = Object.assign(ctx.neutral({ opacity: 0.42, depthWrite: false, contact: false }), { vertexColors: true });
    ctx.illustrate(Object.assign(new THREE.Mesh(geometry, material), { renderOrder: 5 }));
    yield;
  }

  /** What a cell holds in one grain, made once for all that ask. */
  held(level) {
    const { sides, frame, parts, heights } = this, shape = { sides, apothem: frame?.equator?.apothem ?? halfOf(this.pack), top: heights.top };
    return ((this.content ??= {})[level] ??= insidesOf(parts, shape, GRAIN[level]));
  }

  /**
   * What some cells hold, in the colours the legend names it by: one mesh for each kind, each cell turned by a whole number of its sides, so that no two
   * neighbours look alike. `cut`: cells open at the cut, with the faces it leaves; `lifted`: for a cell that is moved as a group.
   */
  *holding(part, list, { cut = false, lifted = false, opacity = 1 } = {}) {
    const { pack, sides, heights } = this, half = halfOf(pack), meshes = [];
    const placed = list.map((cell) => {
      const { at: { x, z }, sides: walls } = this.cell(cell), narrow = Math.min(...walls.map(({ far }) => far)) / half;
      return { position: lifted ? new THREE.Vector3() : new THREE.Vector3(x, cut ? 0 : (chance(x, z, 6) - 0.5) * 0.9, z), turn: turnY(Math.floor(chance(x, z, 5) * sides) * pack.turn), scale: Math.min(1, narrow * 1.02) * (cut ? 1 : 0.95 + 0.07 * chance(x, z, 7)) };
    });
    const centres = new THREE.InstancedBufferAttribute(new Float32Array(placed.flatMap(({ position }) => [position.x, 0, position.z])), 3);
    const shaped = (level, kind) => { const made = this.held(level)[kind].geometry.clone().setAttribute("cellAt", centres); made.userData = {}; return made; };
    for (const [kind, { hue, solid, side = THREE.FrontSide, shade = 0, lid }] of this.held("standard").entries()) {
      if (lid && !cut) continue;
      const material = seenIn(part.material({ hue, opacity, shade, side: cut && !lid ? THREE.DoubleSide : side, roughness: 0.45, rim: 0.15, clip: cut && !lid, contact: Boolean(solid) && opacity === 1, ...(opacity < 1 ? { depthWrite: false } : {}) }), this.within(cut ? CUT + 0.1 : heights.lid), { hold: INSIDE.hold });
      material.userData.wear = "body";
      const mesh = unpressed(instanced(shaped("standard", kind), material, placed), 2);
      mesh.geometry.userData.grain = function* (level) { return shaped(level, kind); };
      this.inner.push(mesh);
      meshes.push(mesh);
      yield;
    }
    return meshes;
  }

  *insides() {
    const { sheet, replacement } = this;
    sheet.add(...(yield* this.holding(sheet, this.closed)));
    sheet.add(...(yield* this.holding(sheet, this.opened.filter((cell) => this.pack.ring(cell) === 1), { cut: true })));
    for (const [k, group] of this.groups.entries()) group.add(...(yield* this.holding(replacement, [this.moved[k]], { lifted: true, opacity: k ? 1 : 0.7 })));
  }

  /** The finished cell in the middle, as it stands there: behind the cell's own parts, which stand at the same places, for as long as both are seen. */
  *middle() {
    if (!this.finished) return;
    const { sheet } = this;
    for (const { hue, opacity, clip, shape } of finishedCell(this.finished)) {
      const material = seenIn(sheet.material({ hue, opacity, clip, side: clip || opacity < 1 ? THREE.DoubleSide : THREE.FrontSide, roughness: 0.42, rim: 0.2, contact: false, depthWrite: opacity === 1 }), this.within(CUT + 0.1), { shaded: true, hold: INSIDE.hold });
      Object.assign(material, { polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 4 });
      const mesh = yield* this.mesh(shape, material, 3, "body");
      this.copy.push(mesh);
      sheet.add(mesh);
      yield;
    }
  }

  // ------------------------------------------------------------ as the camera leaves the cell

  /**
   * How the sheet stands while `fade` of it is there and `cell` of the finished cell still is: what stands in its cells comes as the finished cell goes; the finished
   * cell's own shapes in the middle come faster, behind the ones that go, where those have the sizes they were taken from (`alike`). Returns whether anything changed.
   */
  stand(fade, cell, alike = true) {
    const veiled = fade > 0.4, inner = Math.max(0, Math.min(1, 1 - cell / GIVEN)), copy = alike ? Math.max(0, Math.min(1, (GIVEN - cell) / SOON)) : inner, now = `${veiled} ${inner.toFixed(3)} ${copy.toFixed(3)}`;
    if (now === this.standing || !this.made) return false;
    this.standing = now;
    if (this.veil) this.veil.visible = veiled; // nearly gone, the layer hides nothing
    for (const [list, share] of [[this.inner, inner], [this.copy, copy]]) {
      for (const mesh of list) {
        mesh.visible = share > 0.01;
        mesh.material.userData.share = share;
      }
    }
    return true;
  }
}

/** The sheet with all that is drawn of it, at once (the checks of what the builders draw). */
export function buildSheet(ctx, how) {
  const sheet = new Sheet(ctx, how);
  sheet.finish();
  return sheet;
}
