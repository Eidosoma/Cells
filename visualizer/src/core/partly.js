// A picture drawn only where something moved (31 December 2026). In a living cell (lenses/cell_living.js) the eye rests for most of the time, and from one picture to the next some hundreds or thousands of small
// things go a pixel or two while all else stands; yet all of it was drawn anew each time, and most of what that costs the card is clear things over one another.
//
// So the page's canvas keeps its picture (`preserveDrawingBuffer`, asked for only where a view may use this), and the next one is drawn into it: first all of it is given the depth "nearest", which nothing passes; then
// over each place where a thing stood in the last picture, and each where it stands in this one, a rectangle is cleared and given the depth "far"; and the scene is drawn as ever. The card throws away what falls beside the
// rectangles before it works its colour out. No surface and no shader of the scene knows of it, and what comes out is to the last count the picture drawn whole.
//
// Whole is the rule. A picture is drawn partly only while the view shown names all that moves (`Stage.names`), nobody asked for a frame, and all that the page itself knows of a picture is as it was in the last
// one: the eye, the window, its pixels, the light, and every thing in the scene that the view did not name (`stands`). Else it is drawn whole, and the next still one after it is noted.
//
//   Places   where each thing that moves was drawn last and is drawn now, read from the very numbers the card is given
//   Partly   whether a picture may be, and the rectangles

import * as THREE from "../three.js";
import { solid } from "./passes.js";

/** How many pixels a rectangle goes beyond what its thing covers, on each side: two shaders need not agree on a place to the last bit. */
const SLACK = 1;

const E = new THREE.Vector3();
/** Whether a thing is in the picture: it, and all that holds it. */
const seenIn = (object) => { for (let node = object; node; node = node.parent) if (!node.visible) return false; return true; };
/** Whether a thing takes part in the contact shade (core/passes.js, `before`). */
const shadesIn = (object) => object.isMesh === true && solid(object.material);
const alike = (one, other) => { for (let k = 0; k < one.length; k++) if (one[k] !== other[k]) return false; return true; };

/**
 * Where each of the things that move was drawn (`was`) and is now (`now`): four numbers each, its middle in the scene and its radius, below nought for one that is not there. What is known of a kind of thing:
 *   copies   a mesh's copies: the ball round its shape, as large as each copy is
 *   dots     so many of the page's pixels wide wherever they are
 *   a mesh   by itself
 * `more`, for each: how many of the picture's pixels a dot reaches to each side, and whether the thing takes part in the contact shade, which then reaches beyond it.
 */
export class Places {
  constructor() {
    this.parts = [];
    this.count = 0;
    this.now = this.was = this.more = null;
  }

  /** The things of a picture with `ratio` of its pixels to one of the page's. Returns whether they are those it has already; null: one of them is of a kind it cannot tell. Lists of others are laid anew, and nothing is known of them yet. */
  of(objects, ratio) {
    const known = objects.length === this.parts.length && ratio === this.ratio && this.parts.every(({ object, geometry, material, shades, size, count }, k) => object === objects[k] && object.geometry === geometry && object.material === material && shadesIn(object) === shades && material.size === size && this.many(object) === count);
    if (known) return true;
    let from = 0;
    const parts = objects.map((object) => {
      const { geometry, material } = object, count = this.many(object), one = { object, geometry, material, count, from, shades: shadesIn(object), size: material.size, version: -1, world: new Float64Array(16), there: null };
      from += count;
      if (object.isPoints) return material.sizeAttenuation ? null : one;
      if (!object.isMesh || geometry.isInstancedBufferGeometry || Array.isArray(material)) return null;
      if (!geometry.boundingSphere) geometry.computeBoundingSphere();
      return Object.assign(one, { ball: geometry.boundingSphere, had: object.isInstancedMesh ? new Float32Array(16 * count) : null });
    });
    if (parts.includes(null)) return null;
    Object.assign(this, { parts, count: from, ratio, now: new Float32Array(4 * from), was: new Float32Array(4 * from), more: new Float32Array(2 * from) });
    for (const { object, material, count, from, shades } of parts) for (let k = from; k < from + count; k++) {
      this.more[2 * k] = object.isPoints ? 0.5 * material.size * ratio : 0;
      this.more[2 * k + 1] = shades ? 1 : 0;
    }
    return false;
  }

  many(object) {
    return object.isPoints ? object.geometry.attributes.position.count : object.isInstancedMesh ? object.count : 1;
  }

  /** What was now is what was; and where all of it is now. Returns how many of the things are not as they were. The scene's own frames of reference are to be as they will be drawn (`updateMatrixWorld`). */
  tell() {
    [this.was, this.now] = [this.now, this.was];
    let differ = 0;
    for (const part of this.parts) differ += this.look(part);
    return differ;
  }

  look(part) {
    const { was, now } = this, { object, from, count } = part, world = object.matrixWorld.elements, source = object.isPoints ? object.geometry.attributes.position : object.isInstancedMesh ? object.instanceMatrix : null;
    const there = seenIn(object), until = object.isPoints ? Math.min(count, object.geometry.drawRange.start + object.geometry.drawRange.count) : count, still = alike(world, part.world);
    if (still && part.there === there && part.until === until && part.version === (source?.version ?? 0)) return now.set(was.subarray(4 * from, 4 * (from + count)), 4 * from), 0;
    Object.assign(part, { there, until, version: source?.version ?? 0 });
    part.world.set(world);
    if (!there) return now.fill(-1, 4 * from, 4 * (from + count)), count;
    const [a, b, c, , d, e, f, , g, h, i, , x, y, z] = world;
    if (object.isPoints) {
      const { array } = source;
      for (let k = object.geometry.drawRange.start, p = 3 * k, q = 4 * (from + k); k < until; k++, p += 3, q += 4) {
        const X = array[p], Y = array[p + 1], Z = array[p + 2];
        now[q] = a * X + d * Y + g * Z + x;
        now[q + 1] = b * X + e * Y + h * Z + y;
        now[q + 2] = c * X + f * Y + i * Z + z;
        now[q + 3] = 0;
      }
      if (until < count) now.fill(-1, 4 * (from + until), 4 * (from + count));
      return count;
    }
    const { ball: { center, radius }, had } = part, wide = radius * object.matrixWorld.getMaxScaleOnAxis();
    if (!had) {
      E.copy(center).applyMatrix4(object.matrixWorld).toArray(now, 4 * from);
      this.sized(4 * from + 3, wide);
      return 1;
    }
    // Of copies each number is looked at, for one that only turned is another too.
    const { array } = source, { x: u, y: v, z: w } = center;
    let differ = 0;
    for (let k = 0, m = 0, q = 4 * from; k < count; k++, m += 16, q += 4) {
      let same = still;
      for (let n = m; same && n < m + 16; n++) same = array[n] === had[n];
      if (same && was[q + 3] >= 0) {
        for (let n = q; n < q + 4; n++) now[n] = was[n];
        continue;
      }
      for (let n = m; n < m + 16; n++) had[n] = array[n];
      const X = array[m] * u + array[m + 4] * v + array[m + 8] * w + array[m + 12], Y = array[m + 1] * u + array[m + 5] * v + array[m + 9] * w + array[m + 13], Z = array[m + 2] * u + array[m + 6] * v + array[m + 10] * w + array[m + 14];
      const across = array[m] ** 2 + array[m + 1] ** 2 + array[m + 2] ** 2, up = array[m + 4] ** 2 + array[m + 5] ** 2 + array[m + 6] ** 2, deep = array[m + 8] ** 2 + array[m + 9] ** 2 + array[m + 10] ** 2;
      now[q] = a * X + d * Y + g * Z + x;
      now[q + 1] = b * X + e * Y + h * Z + y;
      now[q + 2] = c * X + f * Y + i * Z + z;
      this.sized(q + 3, wide * Math.sqrt(Math.max(across, up, deep)));
      differ += 1;
    }
    return differ;
  }

  /** A radius, a hair larger or not, so that one that turned on its spot has other numbers than it had. */
  sized(q, radius) {
    this.now[q] = radius;
    if (this.now[q] === this.was[q]) this.now[q] = radius * 1.0001;
  }
}

/** Over the old place and the new of each thing that is not as it was, a rectangle of whole pixels: the outline of its ball as the eye sees it (each side by itself, exactly), and what its shade reaches beyond it. */
const vertexShader = /* glsl */ `
attribute vec4 iNow, iWas; attribute vec2 iMore;
uniform vec2 uPicture;               // the size of the picture drawn into, in its pixels
uniform float uSlack, uReach, uAround; // so many pixels to spare; how far contact shade reaches in the scene, and beyond that by how many pixels it is smoothed
void main() {
  vec4 one = position.z > 0.5 ? iWas : iNow;
  gl_Position = vec4(0.0, 0.0, 2.0, 1.0); // nowhere
  if (iNow == iWas || one.w < 0.0) return;
  vec3 at = (viewMatrix * vec4(one.xyz, 1.0)).xyz;
  float away = -at.z, r = one.w, reach = uReach * iMore.y, nearest = away - r - reach;
  if (away + r <= 0.0) return; // behind the eye
  vec2 low = vec2(0.0), high = uPicture;
  if (nearest > 0.0) {
    vec2 aside = sqrt(at.xy * at.xy + away * away - r * r), scale = vec2(projectionMatrix[0][0], projectionMatrix[1][1]), off = vec2(projectionMatrix[2][0], projectionMatrix[2][1]);
    vec2 from = (at.xy * aside - away * r) / (away * aside + at.xy * r), to = (at.xy * aside + away * r) / (away * aside - at.xy * r);
    vec2 wide = uSlack + iMore.x + iMore.y * (0.5 * reach * scale * uPicture / nearest + uAround);
    low = clamp(floor((0.5 + 0.5 * (scale * from - off)) * uPicture - wide), vec2(0.0), uPicture);
    high = clamp(ceil((0.5 + 0.5 * (scale * to - off)) * uPicture + wide), vec2(0.0), uPicture);
  }
  gl_Position = vec4(2.0 * mix(low, high, position.xy) / uPicture - 1.0, 1.0, 1.0); // as far away as can be
}`;
const fragmentShader = "void main() { gl_FragColor = vec4(0.0); }"; // clear, as the canvas is where nothing stands

/** So many of the shade's own pixels round a changed one are changed too: it is smoothed over six, read between two and put to whole ones. */
const SMOOTHED = 6 + 1 + 1;
/** How long the look's own shimmer (core/materials.js) may stand between two whole pictures, in milliseconds: at nought every picture is whole. */
export const EVERY = 100;

export class Partly {
  constructor(stage) {
    this.stage = stage;
    this.kept = Boolean(stage.renderer.getContext().getContextAttributes?.()?.preserveDrawingBuffer);
    this.every = EVERY;
    this.places = new Places();
    this.picture = []; // what the page knows of the picture on the canvas: the eye, its window and its light
    this.things = new Float64Array(8192); // and what stood in it
    this.noted = false; // whether it is known where all that moves stood in it
    this.time = 0; // and at which moment of the shimmer it was drawn
    this.why = null; // why the last picture was drawn whole, or null where it was not
    this.uniforms = { uPicture: { value: new THREE.Vector2() }, uSlack: { value: SLACK }, uReach: { value: 0 }, uAround: { value: 0 } };
    this.material = new THREE.ShaderMaterial({ uniforms: this.uniforms, vertexShader, fragmentShader, blending: THREE.NoBlending, depthFunc: THREE.AlwaysDepth, toneMapped: false });
    this.sheets = null; // for each of the two lists a mesh in which it is the new one: a picture's new places are the next one's old
  }

  /** Whether the next picture may be drawn partly, as far as that can be said before anything of it is made. `animating`: it comes because something moves. */
  may(animating) {
    const { needsRender, cover, warming, finish, numbers, decoration } = this.stage;
    this.why = !this.kept ? "the canvas lets go of its picture" : needsRender || !animating ? "it was asked for" : cover || warming ? "one picture gives way to another" : finish?.bloom.strength > 0 || finish?.contact.shared ? "its passes" : !this.noted ? "the last one is not known" : numbers.shimmer.value > 0 && 1000 * (decoration.time - this.time) >= this.every ? "the shimmer" : null;
    return this.why === null;
  }

  /** What is known of the picture about to be drawn. Returns whether all but what the view names is as it was in the last one. */
  look() {
    const { kept, stage, places } = this, { scene, camera, renderer, names } = stage, moving = kept ? (names?.() ?? null) : null;
    if (!moving || !this.eye()) return false;
    scene.updateMatrixWorld();
    scene.matrixWorldAutoUpdate = false; // done for this picture, whichever way it is drawn; `Stage.draw` puts it back
    const stood = this.stands(new Set(moving)), known = places.of(moving, renderer.getPixelRatio());
    if (known === false) this.laid();
    return stood && known === true;
  }

  /** The eye, its window and its light. */
  eye() {
    const { stage, picture } = this, { camera, renderer, numbers, finish, sky, sun, scene, level } = stage, { size, reach, strength, power, samples, corners } = finish?.contact ?? {};
    let at = 0, same = true;
    const is = (value) => (picture[at] !== value && ((picture[at] = value), (same = false)), at++);
    camera.updateMatrixWorld();
    camera.matrixWorld.elements.forEach(is);
    camera.projectionMatrix.elements.forEach(is);
    renderer.getDrawingBufferSize(this.uniforms.uPicture.value).toArray().forEach(is);
    [level, renderer.toneMapping, renderer.toneMappingExposure, numbers.translucency.value, numbers.texture.value, numbers.shimmer.value, numbers.drift.value, size, reach, strength, power, samples, corners, sky.intensity, sun.intensity, scene.environment, scene.environmentIntensity].forEach(is);
    return same;
  }

  /** All that is in the scene: which things, how clear and of what colour, and where all stand but those that are named. What only a surface's own shader is told is for the view to say. */
  stands(named) {
    this.at = 0;
    this.same = true;
    this.walk(this.stage.scene, named);
    if (this.stood !== this.at) (this.stood = this.at), (this.same = false);
    return this.same;
  }

  /** One number more of what stood in the picture (`stands`); one that there is not is -1. Written out plainly, for it is gone through before every picture. */
  is(value = -1) {
    const { things, at } = this;
    if (at === things.length) (this.things = new Float64Array(2 * at)).set(things);
    if (this.things[at] !== value) (this.things[at] = value), (this.same = false);
    this.at = at + 1;
  }

  walk(object, named) {
    if (!object.visible) return;
    const { geometry, material, children } = object;
    if (geometry || object.isLight) {
      this.is(object.id);
      if (!geometry) this.is(object.intensity);
      else {
        this.is(geometry.id);
        if (Array.isArray(material)) for (const one of material) this.surface(one);
        else this.surface(material);
      }
      if (!named.has(object)) {
        const { elements } = object.matrixWorld;
        for (let k = 0; k < 16; k++) if (k % 4 < 3) this.is(elements[k]);
        if (geometry) {
          this.is(geometry.attributes.position?.version);
          this.is(geometry.drawRange.count);
          this.is(object.count);
          this.is(object.instanceMatrix?.version);
        }
      }
    }
    for (let k = 0; k < children.length; k++) this.walk(children[k], named);
  }

  surface({ id, opacity, color }) {
    this.is(id);
    this.is(opacity);
    this.is(color?.r);
    this.is(color?.g);
    this.is(color?.b);
  }

  /** Two meshes over the lists that were just laid. */
  laid() {
    this.letGo();
    const { now, was, more } = this.places, held = (array, size, usage) => Object.assign(new THREE.InstancedBufferAttribute(array, size), { usage }), corners = [0, 1].flatMap((old) => [[0, 0, old], [1, 0, old], [1, 1, old], [0, 1, old]]).flat();
    const [one, other] = [now, was].map((array) => held(array, 4, THREE.DynamicDrawUsage)), rest = held(more, 2, THREE.StaticDrawUsage), position = new THREE.BufferAttribute(new Float32Array(corners), 3), index = new THREE.BufferAttribute(new Uint16Array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]), 1);
    this.sheets = [[one, other], [other, one]].map(([iNow, iWas]) => {
      const geometry = Object.assign(new THREE.InstancedBufferGeometry(), { instanceCount: this.places.count });
      for (const [name, attribute] of Object.entries({ position, iNow, iWas, iMore: rest })) geometry.setAttribute(name, attribute);
      return Object.assign(new THREE.Mesh(geometry.setIndex(index), this.material), { frustumCulled: false, matrixAutoUpdate: false });
    });
  }

  /** Where all of it is drawn in the picture under way; the last picture's places are the old ones from here on. Returns how many are not as they were. */
  tell() {
    const differ = this.places.tell(), { now } = this.places;
    this.sheet = this.sheets.find(({ geometry }) => geometry.attributes.iNow.array === now);
    this.sheet.geometry.attributes.iNow.needsUpdate = true;
    this.time = this.stage.numbers.time.value;
    return differ;
  }

  /** After a picture that was drawn whole: it is noted, where it was the eye's second there (`as`: what `look` gave). While the eye moves nothing is. */
  drawnWhole(as) {
    this.noted = as;
    if (as) this.tell();
  }

  /** The picture on the canvas is no longer one that is known. */
  forget() {
    this.noted = false;
  }

  /** The next picture, drawn into the one on the canvas where something moved. */
  draw() {
    const { stage, uniforms } = this, { renderer, scene, camera } = stage, finish = stage.finish?.active ? stage.finish : null, { contact } = finish ?? {}, { depth } = renderer.state.buffers, auto = renderer.autoClear;
    if (!this.tell()) return; // it is the one that is there
    this.noted = false; // should a card that is lost end it in the middle
    try {
      finish?.setSize(stage.width, stage.height);
      finish?.before(scene, camera);
      renderer.setRenderTarget(null);
      depth.setClear(0);
      renderer.clear(false, true, false);
      depth.setClear(1);
      renderer.getDrawingBufferSize(uniforms.uPicture.value);
      uniforms.uReach.value = contact?.size > 0 ? contact.reach : 0;
      uniforms.uAround.value = contact?.size > 0 ? (SMOOTHED * renderer.getPixelRatio()) / contact.size : 0;
      renderer.autoClear = false;
      renderer.render(this.sheet, camera);
      renderer.render(scene, camera);
      finish?.after(true);
    } finally {
      renderer.autoClear = auto;
    }
    this.noted = true;
  }

  letGo() {
    for (const { geometry } of this.sheets ?? []) geometry.dispose();
    this.sheets = null;
  }

  dispose() {
    this.letGo();
    this.material.dispose();
  }
}
