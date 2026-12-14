// What can be pressed shows that it can (docs/spatial_replay_v2/MODELLED_PARTS.md, "How the view would draw it";
// VIEWER_AND_PACKAGER.md, section 15): the part under the pointer, the part chosen, and what an entry of how the run is
// modelled applies to, each outlined on the graphics card by a hull of its own shape drawn a few pixels wider behind it.
//
//   Outline      the lens's one: what is outlined now ({ hover, chosen, marked }), found among the arms' meshes by the
//                page's id, each by the meshes that draw it: an entity's instances of the scene's forms (and of a junction's
//                bands), a body model's parts (a turning part with the parts of the machine at its foot that turn with
//                it; a thread in its forms by its own form, moved by the model's own shader: VIEWER_AND_PACKAGER.md,
//                section 19.5), a population's member (or all of its members) by its own place and heading
//   a hull       one for each mesh outlined, made once for that mesh and kept: the mesh's own geometry, drawn by its back
//                faces in the page's ink, pushed out along its normals by a few pixels on the screen. A hull of instances
//                holds their matrices, copied from the mesh's own after each placing; a member's, its one row
//
// What cannot be pressed never lights: an id is looked for only among meshes the page's press would choose (each with
// its `pick`), and a hull is drawn only where its mesh is shown. Nothing is made at a frame: a frame copies the matrices
// of what is outlined, a few numbers each, into arrays made with the hull; a hull is made the first time its mesh is
// outlined. A see-through volume, a field's slice and anything a press passes through are never outlined.

import * as T from "../three.js";
import { isMemberOf, numberOf, STRIDE } from "./spatial_population.js";

const PIXELS = 2.5; // how far the hull stands out past the shape, on the screen
const LIT_PIXELS = 1; // how far a thin thread's mark of the choice stands out past it, each side (find): two pixels wide at least
const INK = { light: new T.Color("#0b57d0"), dark: new T.Color("#ffd166") };

const PROJECT = /* glsl */ `
uniform float uPx;
uniform vec2 uView;
vec4 spOut(vec3 p, vec3 n) {
  vec4 clip = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
  vec3 v = normalize(mat3(modelViewMatrix) * n);
  float l = length(v.xy);
  clip.xy += (l > 1e-5 ? v.xy / l : vec2(0.0)) * uPx * 2.0 / uView * clip.w;
  return clip;
}`;
const PLAIN_VERTEX = /* glsl */ `${PROJECT}
void main() {
  vec3 p = position, n = normal;
#ifdef USE_INSTANCING
  p = (instanceMatrix * vec4(p, 1.0)).xyz;
  n = mat3(instanceMatrix) * n;
#endif
  gl_Position = spOut(p, n);
}`;
/**
 * A population's member, placed as its drawing places it (spatial_population.js: CROWD_PLACE), from its own row: turned
 * to its heading, or, for a shape placed by a pose track, by its own turn.
 */
const CROWD_VERTEX = /* glsl */ `${PROJECT}
attribute vec3 aSpPlace;
attribute vec3 aSpHead;
attribute vec4 aSpTurn;
uniform vec4 uSpTurn;
uniform vec3 uSpAxis;
uniform float uSpSize;
uniform int uSpPosed;
vec3 spTurn(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
vec4 spArc(vec3 a, vec3 b) {
  float d = dot(a, b);
  if (d < -0.999999) return vec4(normalize(abs(a.x) < 0.9 ? cross(a, vec3(1.0, 0.0, 0.0)) : cross(a, vec3(0.0, 1.0, 0.0))), 0.0);
  return normalize(vec4(cross(a, b), 1.0 + d));
}
void main() {
  if (uSpPosed == 1) {
    gl_Position = spOut(spTurn(aSpTurn, position) * uSpSize + aSpPlace, spTurn(aSpTurn, normal));
    return;
  }
  vec4 q = spArc(uSpAxis, aSpHead);
  gl_Position = spOut(spTurn(q, spTurn(uSpTurn, position) * uSpSize) + aSpPlace, spTurn(q, spTurn(uSpTurn, normal)));
}`;
const FRAGMENT = /* glsl */ `
uniform vec3 uInk;
void main() { gl_FragColor = vec4(uInk, 1.0); }`;
/**
 * A see-through shape's hull and its mask (GLASS_ORDER): a shape drawn as glass writes no depth, so its hull's far side
 * would show through the whole of it, a wash of the ink over everything inside (13 December 2026: a box about a whole
 * medium, under the pointer, turned the picture blue). Its own near side is drawn first, into the depth alone and pushed
 * out by nothing (the mask), and the hull after it, tested against that depth: inside the shape's outline the hull lies
 * behind the mask and is not drawn, so only its rim shows, as an opaque shape's does. An instance whose box (`uLow`,
 * `uHigh`, its geometry's own) holds the eye draws neither: seen from inside, a shape has no outline to show.
 */
const GLASS_VERTEX = /* glsl */ `${PROJECT}
uniform vec3 uLow;
uniform vec3 uHigh;
void main() {
  mat4 world = modelMatrix;
#ifdef USE_INSTANCING
  world = modelMatrix * instanceMatrix;
#endif
  vec3 eye = (inverse(world) * vec4(cameraPosition, 1.0)).xyz;
  if (all(greaterThan(eye, uLow)) && all(lessThan(eye, uHigh))) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }
  vec3 p = position, n = normal;
#ifdef USE_INSTANCING
  p = (instanceMatrix * vec4(p, 1.0)).xyz;
  n = mat3(instanceMatrix) * n;
#endif
  gl_Position = spOut(p, n);
}`;
/** The order a see-through shape's mask and hull are drawn at: after everything else, so that the mask's depth hides nothing drawn. */
export const GLASS_ORDER = 1000;
/**
 * Whether a mesh draws a see-through shape as glass: its near side (spatial_scene.js: its material's `see`, "front"), or
 * faint glass that a press passes into as it would (`shellExit`: a see-through shape faded under a colour).
 */
const seeThrough = (mesh) => Boolean(mesh.userData?.shellExit) || [mesh.material].flat().some((material) => material?.userData?.see === "front");

export class Outline {
  /** `stage` gives the page's theme and its drawing buffer's size; `root` is where the hulls stand (the lens's root). */
  constructor(stage, root) {
    this.stage = stage;
    this.root = root;
    this.size = new T.Vector2(1, 1);
    this.uniforms = { uPx: { value: PIXELS }, uView: { value: this.size }, uInk: { value: new T.Color().copy(INK.light) } };
    this.plain = this.material(PLAIN_VERTEX, this.uniforms);
    // A thin thread chosen, lit (find): its mark pushed out by LIT_PIXELS, in the same ink at the same size of the screen.
    this.litUniforms = { uPx: { value: LIT_PIXELS }, uView: this.uniforms.uView, uInk: this.uniforms.uInk };
    this.plainLit = this.material(PLAIN_VERTEX, this.litUniforms);
    this.hulls = new Map(); // a mesh outlined -> its hull, kept
    this.shown = []; // the hulls drawn now
    this.asked = { hover: null, chosen: null, marked: null }; // the ids outlined, and the entities an entry marks ({ runId, ids })
    this.key = "";
  }

  material(vertexShader, uniforms) {
    const material = new T.ShaderMaterial({ uniforms, vertexShader, fragmentShader: FRAGMENT, side: T.BackSide, depthWrite: false, toneMapped: false });
    material.userData.noContact = true;
    return material;
  }

  /**
   * A see-through shape's hull and its mask (GLASS_VERTEX), for its form's geometry: the hull pushed out as every hull
   * is, its far side, tested against the depth; the mask its near side pushed out by nothing, into the depth alone. Both
   * in the transparent pass, after everything else (GLASS_ORDER).
   */
  glass(geometry) {
    if (!geometry.boundingBox) geometry.computeBoundingBox();
    const bounds = { uLow: { value: geometry.boundingBox.min.clone() }, uHigh: { value: geometry.boundingBox.max.clone() } };
    const hull = this.material(GLASS_VERTEX, { ...this.uniforms, ...bounds });
    hull.transparent = true;
    const mask = this.material(GLASS_VERTEX, { ...this.uniforms, uPx: { value: 0 }, ...bounds });
    Object.assign(mask, { side: T.FrontSide, transparent: true, colorWrite: false, depthWrite: true });
    return { hull, mask };
  }

  /** The hull of one mesh (or of a part a body model draws that no port binds, `own`): made the first time it is outlined, then kept. */
  hullOf(mesh, crowd, own = null) {
    let hull = this.hulls.get(mesh);
    if (hull) return hull;
    if (own) {
      // Its form, each piece placed on the processor at each placing (follow), in the model's own coordinates. A form the
      // model moves on the graphics card (a thread in its forms: `vertex`, with its own `uniforms`) is drawn by the
      // model's own text about the outline's push along the normal, and keeps that material.
      // A thread lit (find) is pushed out by LIT_PIXELS, not by the band's PIXELS.
      const uniforms = own.lit ? this.litUniforms : this.uniforms;
      const made = own.model.ownHull(own.what, own.entity), material = made.vertex ? this.material(made.vertex(PROJECT), { ...uniforms, ...(made.uniforms ?? {}) }) : own.lit ? this.plainLit : null;
      // It stands in the model's own coordinates, where the form a press finds it by stands (`target`: the model's own
      // proxy unless it names another, as a thread in its forms names the form a press finds it by at every level).
      hull = { own, material, target: made.target ?? null, mesh: new T.InstancedMesh(made.geometry, material ?? this.plain, Math.max(1, made.most)) };
      hull.mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
    } else if (crowd) {
      // A member's own row, or every member's: the population's own uniforms, its form's geometry with one row of its own.
      const material = this.material(CROWD_VERTEX, { ...this.uniforms, uSpTurn: crowd.uniforms.uSpTurn, uSpAxis: crowd.uniforms.uSpAxis, uSpSize: crowd.uniforms.uSpSize, uSpPosed: crowd.uniforms.uSpPosed });
      const row = new Float32Array(STRIDE), buffer = new T.InstancedInterleavedBuffer(row, STRIDE, 1);
      const one = new T.InstancedBufferGeometry();
      one.boundingSphere = new T.Sphere(new T.Vector3(), Infinity);
      hull = { crowd, row, buffer, one, mesh: new T.Mesh(one, material), whole: null };
      hull.place = new T.InterleavedBufferAttribute(buffer, 3, 0);
      hull.head = new T.InterleavedBufferAttribute(buffer, 3, 3);
      hull.turn = new T.InterleavedBufferAttribute(buffer, 4, 7);
    } else if (mesh.isInstancedMesh) {
      const count = mesh.instanceMatrix.count, glass = seeThrough(mesh) ? this.glass(mesh.geometry) : null;
      hull = { mesh: new T.InstancedMesh(mesh.geometry, glass?.hull ?? this.plain, Math.max(1, count)), rows: new Int32Array(Math.max(1, count)), n: 0, glass };
      hull.mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
      if (glass) {
        // Its mask: the same instances, its own near side into the depth alone, just before it.
        hull.mask = new T.InstancedMesh(mesh.geometry, glass.mask, Math.max(1, count));
        hull.mask.instanceMatrix = hull.mesh.instanceMatrix;
      }
    } else {
      const glass = seeThrough(mesh) ? this.glass(mesh.geometry) : null;
      hull = { mesh: new T.Mesh(mesh.geometry, glass?.hull ?? this.plain), glass };
      if (glass) hull.mask = new T.Mesh(mesh.geometry, glass.mask);
    }
    const target = (hull.target = own ? (hull.target ?? own.model.ownProxy) : mesh);
    hull.mesh.frustumCulled = false;
    hull.mesh.matrixAutoUpdate = false;
    hull.mesh.matrixWorldAutoUpdate = false;
    hull.mesh.userData.unpickable = true;
    hull.mesh.renderOrder = 1;
    hull.mesh.userData.thin = true; // over a cloud, while one is drawn: a choice is always seen (spatial_cloud.js)
    hull.mesh.visible = false;
    const size = this.size;
    if (hull.mask) {
      // A see-through shape's: its mask, then its hull, after everything else (GLASS_ORDER); the mask shown with its hull
      // (its child), placed as it is, just before it is drawn.
      const mask = hull.mask;
      hull.mesh.renderOrder = GLASS_ORDER + 1;
      mask.renderOrder = GLASS_ORDER;
      mask.frustumCulled = false;
      mask.matrixAutoUpdate = false;
      mask.matrixWorldAutoUpdate = false;
      mask.userData.unpickable = true;
      mask.onBeforeRender = (renderer) => {
        renderer.getDrawingBufferSize(size);
        mask.matrixWorld.copy(target.matrixWorld);
        if (mask.geometry !== mesh.geometry) mask.geometry = mesh.geometry;
        if (hull.rows) mask.count = hull.mesh.count;
      };
      hull.mesh.add(mask);
    }
    hull.mesh.onBeforeRender = (renderer) => {
      renderer.getDrawingBufferSize(size);
      hull.mesh.matrixWorld.copy(target.matrixWorld);
      // A mesh drawn at another level of detail since: its hull takes the same geometry (a reference, nothing made).
      if (!hull.crowd && !hull.own && hull.mesh.geometry !== mesh.geometry) hull.mesh.geometry = mesh.geometry;
    };
    this.root.add(hull.mesh);
    this.hulls.set(mesh, hull);
    return hull;
  }

  /**
   * What is outlined to be found again at the next `set`, though none of its ids changed: where what draws a part did
   * (a body model's threads once their forms are drawn: VIEWER_AND_PACKAGER.md, section 19.10).
   */
  again() {
    this.key = null;
  }

  /**
   * Outline: `hover`, the id under the pointer; `chosen`, the id chosen; `marked`, what an entry applies to ({ arm, ids }
   * of entities), or null. Found again only where one of them changed (or `again` was asked).
   */
  set(arms, { hover, chosen, marked }) {
    const key = `${hover}\n${chosen}\n${marked ? `${marked.arm.run.id}:${[...marked.ids].join(",")}` : ""}\n${arms.map((arm) => arm.scene?.group?.uuid).join(",")}`;
    if (key === this.key) return false;
    this.key = key;
    this.asked = [arms, { hover, chosen, marked }]; // found again where a thread's width on the screen crosses the band (follow)
    for (const hull of this.shown) hull.mesh.visible = false;
    this.shown = [];
    const wanted = new Map(); // a mesh -> { rows: Set of its instances, or "all", member: a row of a population }
    this.litNow = new Map(); // an arm -> the turning parts lit in the ink in place of a band (find)
    this.thin = []; // each thread judged by its width on the screen: { model, part, lit } (find, follow)
    for (const id of [hover, chosen]) if (id) this.find(arms, id, wanted);
    if (marked) for (const one of marked.ids) this.find([marked.arm], `spatial:${marked.arm.run.id}:${one}`, wanted, true);
    // A part thinner on the screen than the band is lit in the ink itself (each arm told, none lit where none is now).
    for (const arm of arms) arm.scene?.body?.light?.(this.litNow.get(arm) ?? [], this.uniforms.uInk.value);
    for (const [mesh, found] of wanted) {
      const hull = this.hullOf(mesh, found.crowd, found.own);
      if (found.crowd) {
        hull.member = found.all ? null : found.member;
        this.crowdRows(hull, found.all);
      } else if (hull.rows) {
        hull.n = 0;
        for (const k of found.rows) hull.rows[hull.n++] = k;
      }
      hull.mesh.visible = true;
      this.shown.push(hull);
    }
    this.follow();
    return true;
  }

  /** The meshes that draw a part (the page's id), into `wanted`: a mesh the page's press would choose it by. */
  find(arms, id, wanted, whole = false) {
    // A part a body model draws that no port binds (spatial_body.js, ownPartId): its pieces, as a press finds them.
    const own = /^spatial-model:([^:]+):([a-z]+):(.+)$/.exec(id ?? "");
    if (own) {
      const model = arms.find((one) => one.run.id === own[1])?.scene?.body?.model;
      if (model?.ownHull?.(own[2], own[3])) wanted.set(`own|${model.root.uuid}|${own[2]}|${own[3]}`, { own: { model, what: own[2], entity: own[3] } });
      return;
    }
    const [, runId, part] = /^spatial:([^:]+):(.+)$/.exec(id) || [];
    const arm = runId ? arms.find((one) => one.run.id === runId) : null;
    if (!arm?.scene?.group) return;
    // A turning part with a machine drawn at its foot: the machine's parts that turn with it are outlined with its thread,
    // as a press on them chooses it, and the thread as it is drawn there (rod_bacterium.js, ownHull "rotor" and
    // "thread"); a form a press finds it by may then say it is not what is outlined (`outlineSkip`: the thread's room).
    const model = arm.scene.body?.model;
    // A thread thinner on the screen than the band (PIXELS each side) would show as the band alone, a dark band along the
    // whole thread: it is lit in the ink itself, as the part chosen (VIEWER_AND_PACKAGER.md, section 19.12), and drawn in
    // the ink LIT_PIXELS wider each side than it is (its form pushed out by as much: a mark of the choice, the picture's
    // own, at least two pixels wide, never the band), and the room it turns in is not outlined; a wider one is outlined
    // as any other part.
    const across = model?.threadPixels?.(part) ?? null, lit = across !== null && across < 2 * PIXELS;
    if (model?.threadPixels) this.thin.push({ model, part, lit });
    if (lit) {
      if (!this.litNow.has(arm)) this.litNow.set(arm, []);
      this.litNow.get(arm).push(part);
    }
    for (const what of ["rotor", "thread"]) {
      if (what === "thread" && lit) {
        // Its mark: the thread's own form where the model outlines one (in its forms, or at the machine's level), else its
        // line as a tube to scale (the model's "mark"), pushed out LIT_PIXELS each side.
        const kind = model.ownHull("thread", part) ? "thread" : model.ownHull("mark", part) ? "mark" : null;
        if (kind) wanted.set(`lit|${model.root.uuid}|${kind}|${part}`, { own: { model, what: kind, entity: part, lit: true } });
        continue;
      }
      if (model?.ownHull?.(what, part)) wanted.set(`own|${model.root.uuid}|${what}|${part}`, { own: { model, what, entity: part } });
    }
    arm.scene.group.traverse((node) => {
      const pick = node.userData?.pick;
      if (!node.isMesh || !pick || node.userData.unpickable || node.userData.field) return;
      const crowd = node.userData.crowdDrawing;
      if (crowd) {
        // A member, by its row; or every member, where the population's own entity is asked for.
        if (whole && part === arm.run.populations?.get(crowd.populationId)?.checked?.data?.entity_id) wanted.set(node, { crowd, all: true });
        else if (!whole && isMemberOf(part, crowd.populationId) && node === crowd.mesh) wanted.set(node, { crowd, member: numberOf(part) });
        return;
      }
      if (typeof pick !== "function") return void (pick === id && wanted.set(node, { rows: null }));
      // A press's own answer for each instance, or for the whole mesh: what a press there would choose. A mesh whose press
      // needs more than that (a field's slice, a sheet's face) is not looked through: nothing of it is outlined by id.
      try {
        if (node.isInstancedMesh) {
          const rows = wanted.get(node)?.rows ?? new Set(), hit = { object: node, instanceId: 0 }, skip = node.userData.outlineSkip;
          for (let k = 0; k < node.count; k += 1) {
            hit.instanceId = k;
            if (pick(hit) === id && !skip?.(k)) rows.add(k);
          }
          if (rows.size) wanted.set(node, { rows });
        } else if (pick({ object: node }) === id) wanted.set(node, { rows: null });
      } catch {
        // its press needs a place or a face pressed
      }
    });
    // A thread lit in the ink: the room a press finds it by is not outlined either.
    const rooms = lit ? model?.rooms : null, found = rooms ? wanted.get(rooms) : null;
    if (found?.rows) {
      found.rows.delete(model.turning.findIndex((one) => one.entity === part));
      if (!found.rows.size) wanted.delete(rooms);
    }
  }

  /** A population's hull: every member's rows (its drawing's own attributes), or the one member's row, found by its number. */
  crowdRows(hull, all) {
    const crowd = hull.crowd, set = crowd.sets[0], geometry = crowd.mesh.geometry;
    hull.geometryOf = geometry;
    hull.one.index = geometry.index;
    hull.one.setAttribute("position", geometry.attributes.position);
    hull.one.setAttribute("normal", geometry.attributes.normal);
    if (all) {
      hull.one.setAttribute("aSpPlace", set.place);
      hull.one.setAttribute("aSpHead", set.head);
      hull.one.setAttribute("aSpTurn", set.turn);
      hull.one.instanceCount = set.count;
      return;
    }
    hull.one.setAttribute("aSpPlace", hull.place);
    hull.one.setAttribute("aSpHead", hull.head);
    hull.one.setAttribute("aSpTurn", hull.turn);
    hull.one.instanceCount = 1;
  }

  /**
   * After each placing: each hull of instances takes its instances' matrices, a member's hull its row. Nothing is made.
   * A thread whose width on the screen has crossed the band since it was found (the camera came nearer or went further)
   * is found again, lit or outlined as it now is; a thread lit takes the ink of the page's theme.
   */
  follow() {
    if (this.thin?.some(({ model, part, lit }) => { const across = model.threadPixels(part); return (across !== null && across < 2 * PIXELS) !== lit; })) {
      this.key = null;
      this.set(...this.asked);
    }
    for (const hull of this.shown) {
      if (hull.own) {
        const { model, what, entity } = hull.own;
        hull.mesh.count = model.ownMatrices(what, entity, hull.mesh.instanceMatrix.array);
        hull.mesh.instanceMatrix.needsUpdate = true;
        hull.mesh.visible = hull.mesh.count > 0 && Boolean(hull.target?.parent?.visible);
        continue;
      }
      if (hull.crowd) {
        const set = hull.crowd.sets[0];
        // A population drawn at another level of detail since: its hull takes that level's form.
        if (hull.geometryOf !== hull.crowd.mesh.geometry) this.crowdRows(hull, hull.member === null);
        if (hull.member === null) {
          hull.one.instanceCount = set.count;
          continue;
        }
        // The member's row, among its forms or its flat marks (a member a few pixels across): kept from the last placing,
        // found again where it moved; outlined by its form's hull at its place either way.
        let which = hull.which ?? 0, k = hull.k ?? -1;
        const at = hull.crowd.sets[which];
        if (!(k >= 0 && k < at.count && at.numbers[k] === hull.member)) {
          k = -1;
          for (which = 0; which < 2 && k < 0; which += 1) {
            const one = hull.crowd.sets[which];
            for (let j = 0; j < one.count; j += 1) if (one.numbers[j] === hull.member) (k = j), (j = one.count);
          }
          which -= 1;
          hull.which = which;
          hull.k = k;
        }
        hull.mesh.visible = k >= 0;
        if (k >= 0) {
          const from = hull.crowd.sets[which].array;
          for (let e = 0; e < STRIDE; e += 1) hull.row[e] = from[k * STRIDE + e];
          hull.buffer.needsUpdate = true;
        }
        continue;
      }
      if (!hull.rows) continue;
      const from = hull.target.instanceMatrix.array, to = hull.mesh.instanceMatrix.array;
      for (let j = 0; j < hull.n; j += 1) for (let e = 0, a = hull.rows[j] * 16, b = j * 16; e < 16; e += 1) to[b + e] = from[a + e];
      hull.mesh.count = hull.n;
      hull.mesh.instanceMatrix.needsUpdate = true;
    }
    this.uniforms.uInk.value.copy(this.stage?.palette?.dark ? INK.dark : INK.light);
    for (const [arm, parts] of this.litNow ?? []) arm.scene?.body?.light?.(parts, this.uniforms.uInk.value);
  }

  /** What is outlined now, for a check: [{ instances | member | all }] by mesh, and how many hulls are kept. */
  state() {
    return { shown: this.shown.map((hull) => (hull.own ? { own: hull.own.what, drawn: hull.mesh.visible, ...(hull.own.lit ? { lit: true } : {}) } : hull.crowd ? { member: hull.member, all: hull.member === null, drawn: hull.mesh.visible } : { instances: hull.rows ? hull.n : null, drawn: hull.mesh.visible })), kept: this.hulls.size };
  }

  /** Let go of every hull (the geometries are their meshes' own, and stay theirs). */
  dispose() {
    for (const hull of this.hulls.values()) {
      this.root.remove(hull.mesh);
      if (hull.crowd) (hull.one.dispose(), hull.mesh.material.dispose());
      hull.material?.dispose();
      if (hull.glass) (hull.glass.hull.dispose(), hull.glass.mask.dispose());
    }
    this.plain.dispose();
    this.plainLit.dispose();
    this.hulls.clear();
    this.shown = [];
  }
}
