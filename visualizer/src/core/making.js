// What the next picture needs, made beforehand in small pieces while the one shown stands, moves and answers (core/stage.js,
// `changeWhenMade`): surfaces, shapes, the light's own pictures and, above all, shaders. What is made here is shown by nothing until
// the change itself.
//
// A list of pieces is an iterator. Each `next()` does one small piece of work; one that gives LATER has nothing to do but wait for the
// graphics card, and the rest is left for the next frame.
//
// Shaders were the greater part of the page's standing still at a change (24 December 2026: 1.2 to 1.5 s of 2). A browser makes them beside the
// page, some 25 ms each; but three.js asks after a shader the first time it draws with it, and that question is answered only
// when it, and all that were asked for before it, are made. So here they are asked for a few at a time, and asked after once the card has said that it is done.

import * as THREE from "../three.js";

/** What a piece gives where there is nothing to do before the card is further: go on in the next frame. */
export const LATER = Symbol("later");
/** How long the pieces of one frame may take together, in milliseconds: the last one begun is finished. */
export const PIECES_MS = 16;
/** How many shaders are on their way at once: more would have the card make nothing but shaders, and the picture that stands would stutter. */
const ABREAST = 3;

/**
 * A thing of the same kind with the same fields: what they hold is shared, not copied. Never `Object.create(thing)`: an object that has served as a prototype has
 * a hidden class of its own from then on, and whatever walks over many such reads each of them anew. 300 meshes that had been lent so once took 950 us to
 * walk, where it was 8, for as long as the page stood (2 January 2027). What three.js defines so that it is not copied is left out: an object's number and its two view matrices, which only drawing reads.
 */
export const likeness = (thing, more) => Object.assign(Object.create(Object.getPrototypeOf(thing)), thing, more);

/** `object` as it would be in another surface and another shape: three.js reads from it what kind of thing it is, and the object itself is not touched. It is as the object was when it was asked for. */
export const asIf = (object, material, geometry = object.geometry) => likeness(object, { material, geometry });

/** Lists of pieces taken in turns, so that where one waits for the card another goes on. */
export function* together(...lists) {
  for (let left = lists; left.length; ) {
    let waiting = 0;
    for (const list of left) {
      const { done, value } = list.next();
      if (done) left = left.filter((other) => other !== list);
      else if (value === LATER) waiting += 1;
      else yield;
    }
    if (left.length && waiting === left.length) yield LATER;
  }
}

/**
 * `surface` on a sheet over the whole picture, to have its shader made ahead. Whether a shape has facings is part of what three.js knows a shader by
 * (since 0.188), and the shape that three.js's own FullScreenQuad draws with has none: a shader made for a plane with facings is made once more in the first picture.
 */
export function sheetOf(surface) {
  const shape = new THREE.BufferGeometry();
  for (const [name, size] of [["position", 3], ["uv", 2]]) shape.setAttribute(name, new THREE.BufferAttribute(new Float32Array(3 * size), size));
  return new THREE.Mesh(shape, surface);
}

let nothing = null, nowhere = null;
/** Draws a thing with nothing in it, cut as `cuts` say, or with a shape in it (`geometry`), into a picture of one pixel that nobody sees: not on the page's canvas, which would then be empty until its next picture. */
function drawNowhere(renderer, camera, { cuts: { clippingPlanes = null, clipIntersection = false } = {}, geometry = null } = {}) {
  if (!nothing) {
    const none = new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(9), 3)).setDrawRange(0, 0);
    const surface = new THREE.RawShaderMaterial({ depthTest: false, depthWrite: false, vertexShader: "attribute vec3 position; void main() { gl_Position = vec4(position, 1.0); }", fragmentShader: "void main() { gl_FragColor = vec4(0.0); }" });
    nothing = new THREE.Scene().add(Object.assign(new THREE.Mesh(none, surface), { frustumCulled: false }));
    nowhere = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: false });
  }
  const [mesh] = nothing.children, empty = mesh.geometry, kept = renderer.getRenderTarget(), counted = renderer.info.render, { calls, triangles, points, lines } = counted ?? {};
  Object.assign(mesh.material, { clippingPlanes, clipIntersection });
  if (geometry) mesh.geometry = geometry;
  renderer.setRenderTarget(nowhere);
  renderer.render(nothing, camera);
  renderer.setRenderTarget(kept);
  mesh.geometry = empty;
  if (counted) Object.assign(counted, { calls, triangles, points, lines }); // what is counted there is the last picture the visitor saw
}

/** The pieces that have the card hold the points and faces of `geometries`, which three.js else sends it with the first picture that shows them. */
export function* heldByCard(renderer, camera, geometries) {
  for (const geometry of geometries) {
    drawNowhere(renderer, camera, { geometry });
    yield;
  }
}

/** Has three.js ask for the shader (or the two, for a glass drawn from both sides) that `thing` is drawn with. */
function ask(renderer, thing, { scene, camera, target, toneMapping, shadows }) {
  const kept = [renderer.getRenderTarget(), renderer.toneMapping, renderer.shadowMap?.type];
  if (target !== undefined) renderer.setRenderTarget(target);
  if (toneMapping !== undefined) renderer.toneMapping = toneMapping;
  if (shadows !== undefined) renderer.shadowMap.type = shadows;
  // three.js counts a surface's cuts as it draws with it, and not where it is asked for a shader (`compile`): the shader is then made with the cuts of
  // whatever was drawn last, and made again, rightly, at the first picture. So a thing with nothing in it and the same cuts is drawn first.
  drawNowhere(renderer, camera, { cuts: thing.material });
  renderer.compile({ traverse: (callback) => callback(thing), traverseVisible() {} }, camera, scene); // the lights are the scene's
  // It draws with the shader asked for last while the same lamps shine, and does not see that this one was for another kind of shadow: a lit surface is set up again when it is next drawn.
  if (renderer.properties.get(thing.material).needsLights) thing.material.needsUpdate = true;
  renderer.toneMapping = kept[1];
  if (shadows !== undefined) renderer.shadowMap.type = kept[2];
  if (target !== undefined) renderer.setRenderTarget(kept[0]);
}

/** The same as it is once it has faded a little, where it is solid now, or stands whole, where it is seen through: three.js has another shader for each. The surface is left as it is. */
function askTurned(renderer, thing, how) {
  const { material } = thing, own = Object.getOwnPropertyDescriptor(material, "transparent");
  Object.defineProperty(material, "transparent", { value: !material.transparent, configurable: true });
  ask(renderer, thing, how);
  Object.defineProperty(material, "transparent", own);
  ask(renderer, thing, how); // three.js draws with the one asked for last
}

/** Tells, without waiting for the answer, whether the card has done all it was asked up to here. Of a mark set before the page lost the card and had it back it says nothing (null), ever: there is nothing to wait for then. */
function doneWith(gl) {
  const mark = gl.fenceSync?.(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
  gl.flush?.();
  return () => !mark || gl.isContextLost() || [gl.SIGNALED, null].includes(gl.getSyncParameter(mark, gl.SYNC_STATUS));
}

/** What a shader depends on beside the surface: two things of one surface that are alike in it are drawn by one. */
const kindOf = ({ isInstancedMesh, instanceColor, morphTexture, isBatchedMesh, isSkinnedMesh, isPoints, geometry: { attributes, morphAttributes } }) =>
  [attributes.normal, isInstancedMesh, instanceColor, morphTexture, isBatchedMesh, isSkinnedMesh, isPoints && attributes.uv, attributes.tangent, attributes.color?.itemSize === 4, morphAttributes.position].map((fact) => (fact ? 1 : 0)).join("");

/** Shaders asked for and not yet there. A list left in the middle leaves its own here, and the next one that needs them waits for them too. */
const awaited = new WeakSet();

/**
 * The pieces that have the shaders of `things` (meshes, lines, points; see `asIf`) ready to be drawn with. In what picture they are to be drawn:
 *   scene, camera   the scene whose lights fall on them, and the eye;
 *   target          the picture they are drawn into, where it is not the page's own;
 *   toneMapping     the light's curve then, where it is to be another than now;
 *   shadows         the kind of shadow then, likewise: three.js makes every shader anew for another;
 *   turns           tells of a surface whether it is to turn from solid to seen through, or back, while it is drawn: it has the shaders of both.
 * A shader is kept as long as a surface that asked for it: the caller keeps the surfaces.
 */
export function* shadersOf(renderer, things, how) {
  const gl = renderer.getContext(), under = [], asked = new Map(), stands = (program) => renderer.info.programs.includes(program);
  const finish = function* ({ coming, over }) {
    while (!over() || coming.some((program) => stands(program) && !program.isReady())) yield LATER;
    for (const program of coming.filter((one) => awaited.has(one) && stands(one))) {
      program.getUniforms(); // three.js's own first question, which the picture would else wait for
      awaited.delete(program);
      yield;
    }
  };
  for (const thing of things) {
    const { material } = thing, kind = kindOf(thing);
    if (asked.get(material)?.has(kind)) continue;
    asked.set(material, (asked.get(material) ?? new Set()).add(kind));
    for (const asks of how.turns?.(material) ? [ask, askTurned] : [ask]) {
      const had = renderer.info.programs.length;
      asks(renderer, thing, how);
      for (const program of renderer.info.programs.slice(had)) awaited.add(program);
      const coming = [...(renderer.properties.get(material).programs?.values() ?? [])].filter((program) => awaited.has(program));
      if (coming.length) under.push({ coming, over: doneWith(gl) });
      yield;
      while (under.length >= ABREAST) yield* finish(under.shift());
    }
  }
  while (under.length) yield* finish(under.shift());
}
