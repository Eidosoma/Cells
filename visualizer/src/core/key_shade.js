// Soft shadows of a view's key light on the surfaces that ask for them, and on nothing else (the Cell view above
// Standard, lenses/cell_levels.js).
//
// The light is one large lamp, taken as several small ones side by side (`lampsOf`, core/shadow.js), so that a shadow
// is sharp at the foot of a thing and wider the farther it falls. three.js can do that with as many lights, each with
// its shadow: every surface of the scene is then lit once for each of them, and every shader in the scene is made again
// when they come and go. Here the lamps are one light to every surface, and what differs between them, which of them a
// place can see, is read from one picture that holds a view of the casters for each lamp, by the card's own comparison.
// The rest of the scene knows nothing of it: it is lit by the same light as before, casts nothing and takes nothing.
//
// The pictures are drawn when something that casts has changed (`due`), never for a turn of the camera; and beforehand, in pieces, for a
// look that is about to be put on (`making`).

import * as THREE from "../three.js";
import { shadersOf } from "./making.js";
import { discOf, fitShadow } from "./shadow.js";

/** The faces of a caster drawn into the lamps' pictures: those turned from the light, as three.js has it, so that a lit face never shades itself. */
const FACING = { [THREE.FrontSide]: THREE.BackSide, [THREE.BackSide]: THREE.FrontSide, [THREE.DoubleSide]: THREE.DoubleSide };

/** The lines a lit material's fragment shader needs before its own (`#include <common>`). `keyLit` says how much of the key light reaches a place: 0 to 1. */
export const KEY_SHADE_HEAD = /* glsl */ `
uniform highp sampler2DShadow uKeyMap; uniform mat4 uKeyAt; uniform vec4 uKeyLamps[KEY_LAMPS]; uniform vec4 uKeyEdge; uniform vec2 uKeyTile;
// uKeyEdge: how wide a shadow's edge is, how far a surface is read off itself, how much of the light a shadow takes, the depth at which the lamps' pictures lie on each other.
float keyLit(vec3 view, vec3 facing) {
  vec3 at = (uKeyAt * vec4(view + facing * uKeyEdge.y, 1.0)).xyz;
  if (at.x <= 0.0 || at.x >= 1.0 || at.y <= 0.0 || at.y >= 1.0 || at.z >= 1.0) return 1.0;
  float lit = 0.0;
  for (int k = 0; k < KEY_LAMPS; k++) {
    vec2 seen = at.xy + (at.z - uKeyEdge.w) * uKeyLamps[k].zw;
    // Two places, one on each side of it, turned a little further for each lamp: each is the card's own mean of four.
    float turn = float(k) * 2.399963;
    for (int j = 0; j < 2; j++) {
      vec2 off = uKeyEdge.x * vec2(cos(turn), sin(turn));
      lit += texture(uKeyMap, vec3((uKeyLamps[k].xy + clamp(seen + off, 0.002, 0.998)) * uKeyTile, at.z));
      turn += PI;
    }
  }
  return 1.0 - uKeyEdge.z * (1.0 - lit / float(2 * KEY_LAMPS));
}
`;

/**
 * three.js's own loop over the lights, with what the key light gives multiplied by `keyShade`, which the shader works out
 * before it. The key light is the scene's first directional light (the stage's sun: nothing in the scene is lit before it).
 */
export const lightsWithKeyShade = () => THREE.ShaderChunk.lights_fragment_begin.replace("getDirectionalLightInfo( directionalLight, directLight );", "getDirectionalLightInfo( directionalLight, directLight );\n#if UNROLLED_LOOP_INDEX == 0\n\t\tdirectLight.color *= keyShade;\n#endif");

export class KeyShade {
  /** `lamps`: how many; `apart`: how far each stands from their middle, as a share of the way to it; `map`: the side of each one's picture, in texels; `soft`: a shadow's edge, as a share of the room held; `strength`: how much of the light a shadow takes. */
  constructor(renderer, { lamps, apart, map, soft, strength }) {
    Object.assign(this, { renderer, apart, map, soft });
    this.places = discOf(lamps);
    this.across = Math.ceil(Math.sqrt(lamps));
    this.down = Math.ceil(lamps / this.across);
    this.sun = new THREE.DirectionalLight(); // never in a scene: it holds the room its shadow is fitted to
    this.eye = new THREE.OrthographicCamera();
    this.eye.matrixAutoUpdate = this.eye.matrixWorldAutoUpdate = false;
    this.toLight = new THREE.Matrix4(); // from the scene to the lamps' picture: across, up and into it, each 0 to 1
    this.casters = new THREE.Scene();
    this.faces = new Map(); // a caster's faces and its cut -> the surface it is drawn with
    this.asked = this.drawn = 0; // how often what casts has changed, and up to which change the pictures are drawn
    this.again = () => (this.asked += 1); // a lost graphics context came back without them
    renderer.domElement?.addEventListener?.("webglcontextrestored", this.again);
    this.uniforms = {
      uKeyMap: { value: null }, uKeyAt: { value: new THREE.Matrix4() }, uKeyLamps: { value: this.places.map((_, k) => new THREE.Vector4(k % this.across, Math.floor(k / this.across), 0, 0)) },
      uKeyEdge: { value: new THREE.Vector4(0, 0, strength, 0) }, uKeyTile: { value: new THREE.Vector2(1 / this.across, 1 / this.down) },
    };
  }

  /** Whether something that casts has changed since the pictures were drawn. */
  get due() {
    return this.asked !== this.drawn;
  }

  /** What a material's shader is made with, beside KEY_SHADE_HEAD. */
  get defines() {
    return { KEY_LAMPS: this.places.length };
  }

  /** The room that holds what casts and what is shaded (a box, in the scene's units), and the way to the light. */
  fit(region, direction) {
    const { sun, eye, uniforms } = this, { shadow } = sun;
    fitShadow(sun, { region, direction, map: this.map, soft: this.soft });
    sun.updateMatrixWorld();
    shadow.updateMatrices(sun);
    const { camera } = shadow, side = 2 * camera.right, far = camera.far, stand = sun.position.distanceTo(sun.target.position);
    // The lamps' pictures lie on each other in the room's middle and slide apart above and below it: room for that, and for the edge.
    const most = this.apart * Math.max(...this.places.map(([x, y]) => Math.hypot(x, y))), half = camera.right + most * Math.max(stand, far - stand) + 2 * this.soft * side;
    this.places.forEach(([x, y], k) => {
      uniforms.uKeyLamps.value[k].z = (far * this.apart * x) / (2 * half);
      uniforms.uKeyLamps.value[k].w = (far * this.apart * y) / (2 * half);
    });
    uniforms.uKeyEdge.value.set((this.soft * side) / (2 * half), 1.5 * this.soft * side, uniforms.uKeyEdge.value.z, stand / far);
    Object.assign(eye, { half, far, stand });
    eye.matrixWorld.copy(camera.matrixWorld);
    eye.matrixWorldInverse.copy(camera.matrixWorldInverse);
    this.toLight.set(0.5 / half, 0, 0, 0.5, 0, 0.5 / half, 0, 0.5, 0, 0, -1 / far, 0, 0, 0, 0, 1).multiply(eye.matrixWorldInverse);
    this.asked += 1;
  }

  /** What casts: meshes as they stand, each with the geometry it is drawn with. */
  cast(meshes) {
    this.casters.clear();
    for (const mesh of meshes) {
      const { material, geometry } = mesh, key = `${material.side}|${material.clippingPlanes?.length ? material.clippingPlanes[0].constant : ""}`;
      if (!this.faces.has(key)) this.faces.set(key, new THREE.MeshBasicMaterial({ colorWrite: false, side: FACING[material.side], clippingPlanes: material.clippingPlanes }));
      const own = mesh.isInstancedMesh ? new THREE.InstancedMesh(geometry, this.faces.get(key), 0) : new THREE.Mesh(geometry, this.faces.get(key));
      if (mesh.isInstancedMesh) Object.assign(own, { instanceMatrix: mesh.instanceMatrix, count: mesh.count });
      own.matrixAutoUpdate = own.frustumCulled = false;
      own.matrix.copy(mesh.matrixWorld);
      own.matrixWorldNeedsUpdate = true;
      this.casters.add(own);
    }
    this.asked += 1;
  }

  /** Before each picture: the lamps' own drawn again where something that casts has changed, and where a place seen by `camera` lies in them. */
  follow(camera) {
    if (this.due) this.draw();
    this.uniforms.uKeyAt.value.multiplyMatrices(this.toLight, camera.matrixWorld);
  }

  draw() {
    for (const lamp of this.drawing()) void lamp;
  }

  /** The lamps' pictures, as pieces (core/making.js): their shaders first, then one lamp after another. Nothing where they stand as they should. */
  *making() {
    if (!this.due) return;
    yield* shadersOf(this.renderer, [...this.casters.children], { scene: this.casters, camera: this.eye, target: this.room() });
    yield* this.drawing();
  }

  /** The picture that holds the lamps' own, side by side. */
  room() {
    const { uniforms, map } = this;
    if (!this.target) {
      const depthTexture = new THREE.DepthTexture(map * this.across, map * this.down, THREE.UnsignedIntType);
      Object.assign(depthTexture, { compareFunction: THREE.LessEqualCompare, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter });
      this.target = new THREE.WebGLRenderTarget(map * this.across, map * this.down, { depthTexture, format: THREE.RedFormat, type: THREE.UnsignedByteType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false });
      this.target.scissorTest = true;
      uniforms.uKeyMap.value = depthTexture;
    }
    return this.target;
  }

  /** One lamp's picture after another. They count as drawn once the last is, and only as far as nothing that casts has changed since the first. */
  *drawing() {
    const { renderer, eye, map, asked } = this, { half, far, stand } = eye;
    this.room();
    for (const [k, [x, y]] of this.places.entries()) {
      const kept = renderer.getRenderTarget(), clears = renderer.autoClear;
      const [left, up] = [x, y].map((place) => (this.apart * place) / half), at = [(k % this.across) * map, Math.floor(k / this.across) * map, map, map];
      eye.projectionMatrix.set(1 / half, 0, -left, -left * stand, 0, 1 / half, -up, -up * stand, 0, 0, -2 / far, -1, 0, 0, 0, 1);
      eye.projectionMatrixInverse.copy(eye.projectionMatrix).invert();
      this.target.viewport.set(...at);
      this.target.scissor.set(...at);
      renderer.autoClear = true;
      renderer.setRenderTarget(this.target);
      renderer.render(this.casters, eye);
      renderer.autoClear = clears;
      renderer.setRenderTarget(kept);
      yield;
    }
    this.drawn = asked;
  }

  /** The lamps' pictures let go, large as they are, to be drawn when they are next looked at. What casts, and what it is drawn with, stays. */
  drop() {
    this.target?.depthTexture.dispose();
    this.target?.dispose();
    this.target = this.uniforms.uKeyMap.value = null;
    this.asked += 1;
  }

  dispose() {
    this.renderer.domElement?.removeEventListener?.("webglcontextrestored", this.again);
    this.casters.clear();
    for (const material of this.faces.values()) material.dispose();
    this.faces.clear();
    this.drop();
  }
}
