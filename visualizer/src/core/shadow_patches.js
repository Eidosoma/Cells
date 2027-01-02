// One look before seventeen (30 December 2026). To soften a shadow's edge, a lit surface looks seventeen times into the shadow of each lamp
// (core/settled/light.js), and a sun of eight lamps has it look 136 times for every pixel; yet nearly everywhere all seventeen find the same: the
// place is lit, or it is dark. So beside the shadows' own pictures there is a small one that holds, for each patch of them, the nearest and
// the farthest depth in it and in the patches round it. A place nearer to the lamp than all of that is lit whatever it looks at, one farther than all of it
// is dark, and only where neither holds, along a shadow's edge, does it look seventeen times. What comes out is the same number.
//
// The small picture is made when a shadow has been drawn, with the next picture of the scene, which is asked for at once (`owes`): turning the camera
// draws none. While a shadow is about to be drawn anew its patches are blank, which the surfaces read as "not known", and they look as they always did.

import * as THREE from "../three.js";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";
import { sheetOf, shadersOf } from "./making.js";
import { PATCH, PATCHES, PATCHES_ACROSS } from "./settled/light.js";
import { slim } from "./shadow.js";

const pass = (uniforms, body) => new THREE.ShaderMaterial({ uniforms, vertexShader: "void main() { gl_Position = vec4(position.xy, 0.0, 1.0); }", fragmentShader: body, blending: THREE.NoBlending, depthTest: false, depthWrite: false, toneMapped: false });

export class ShadowPatches {
  constructor(renderer) {
    this.renderer = renderer;
    this.tiles = []; // for each lamp, in three.js's order, whose shadow its patches are of, or null where they are blank
    this.drawn = new WeakMap(); // how often each lamp's shadow has been drawn
    this.renewed = []; // the shadows that are kept, and that the last picture drew anew
    this.side = 0; // of one lamp's patches
    const tile = { value: new THREE.Vector2() }, side = { value: 0 }; // where in the picture the lamp's patches stand
    this.rough = new THREE.WebGLRenderTarget(1, 1, { type: THREE.FloatType, format: THREE.RGFormat, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthBuffer: false });
    this.seen = pass({ tMap: { value: null }, uTile: tile }, /* glsl */ `
uniform highp sampler2D tMap; uniform ivec2 uTile;
void main() {
  ivec2 at = (ivec2(gl_FragCoord.xy) - uTile) * ${PATCH};
  vec2 seen = vec2(2.0, 0.0);
  for (int y = 0; y < ${PATCH}; y++) for (int x = 0; x < ${PATCH}; x++) { float depth = texelFetch(tMap, at + ivec2(x, y), 0).r; seen = vec2(min(seen.x, depth), max(seen.y, depth)); }
  gl_FragColor = vec4(seen, 0.0, 1.0);
}`);
    this.round = pass({ tRough: { value: this.rough.texture }, uTile: tile, uSide: side, uKnown: { value: 1 } }, /* glsl */ `
uniform highp sampler2D tRough; uniform ivec2 uTile; uniform int uSide; uniform float uKnown;
void main() {
  ivec2 at = ivec2(gl_FragCoord.xy) - uTile;
  vec2 seen = vec2(2.0, 0.0);
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { vec2 one = texelFetch(tRough, uTile + clamp(at + ivec2(x, y), ivec2(0), ivec2(uSide - 1)), 0).rg; seen = vec2(min(seen.x, one.x), max(seen.y, one.y)); }
  gl_FragColor = vec4(seen * uKnown, 0.0, 1.0);
}`);
    this.quad = new FullScreenQuad(null);
  }

  /** How often a lamp's shadow has been drawn: three.js lays its camera anew each time, just before. Its picture is then there, and takes no more of the card than it needs (`slim`). */
  timesDrawn(shadow) {
    if (!this.drawn.has(shadow)) {
      const count = { times: 0 }, lay = shadow.updateMatrices;
      shadow.updateMatrices = function (...given) {
        count.times += 1;
        slim(shadow);
        return lay.apply(this, given);
      };
      this.drawn.set(shadow, count);
    }
    return this.drawn.get(shadow).times;
  }

  /** Whether patches can be told of a shadow as it stands. */
  tells({ map, mapSize, radius }) {
    return Boolean(map?.depthTexture) && this.renderer.shadowMap.type === THREE.BasicShadowMap && radius <= PATCH && mapSize.x === mapSize.y && mapSize.x === map.width;
  }

  /** After a picture: whether the next one will make patches of a shadow this one drew. At rest no other picture would come, and the first turn would make them. Said once for each time a shadow is drawn. */
  owes() {
    return this.renewed.splice(0).some((shadow) => !shadow.needsUpdate && this.tells(shadow));
  }

  /** The pieces that make its two shaders ready (core/making.js). */
  *making(camera) {
    for (const [surface, target] of [[this.seen, this.rough], [this.round, PATCHES]]) {
      const quad = sheetOf(surface);
      yield* shadersOf(this.renderer, [quad], { scene: quad, camera, target });
    }
  }

  /** Before a picture of the scene: the patches of the shadows drawn since are made, and those of the ones this picture will draw anew are blanked. */
  update(scene, camera) {
    const { shadowMap } = this.renderer, lamps = [];
    this.renewed.length = 0;
    if (!shadowMap?.enabled || !this.renderer.extensions.has("EXT_color_buffer_float")) return;
    scene.traverseVisible((object) => object.isDirectionalLight && object.castShadow && object.layers.test(camera.layers) && lamps.push(object));
    const anew = shadowMap.autoUpdate || shadowMap.needsUpdate, side = Math.max(0, ...lamps.map(({ shadow }) => shadow.mapSize.x)) / PATCH;
    for (const [k, { shadow }] of lamps.entries()) {
      const { map, mapSize } = shadow, times = this.timesDrawn(shadow), had = this.tiles[k] ?? null, drawn = anew && (shadow.autoUpdate || shadow.needsUpdate);
      if (drawn && !shadow.autoUpdate) this.renewed.push(shadow);
      if (drawn || !this.tells(shadow) || mapSize.x / PATCH !== side) {
        if (had) this.draw(k, null);
        this.tiles[k] = null;
      } else if (had?.map !== map || had.times !== times || this.side !== side) {
        this.setSize(side, lamps.length);
        this.draw(k, map.depthTexture);
        this.tiles[k] = { map, times };
      }
    }
  }

  setSize(side, lamps) {
    const width = side * PATCHES_ACROSS, height = side * Math.ceil(lamps / PATCHES_ACROSS);
    if (this.side === side && PATCHES.height >= height) return;
    this.side = side;
    this.tiles.length = 0; // a picture of another size begins blank
    this.rough.setSize(width, height);
    PATCHES.setSize(width, height);
  }

  /** One lamp's patches, from its shadow's depth; or blank. */
  draw(k, depth) {
    const { renderer, side, quad } = this, auto = renderer.autoClear, had = renderer.getRenderTarget(), x = (k % PATCHES_ACROSS) * side, y = Math.floor(k / PATCHES_ACROSS) * side;
    renderer.autoClear = false;
    this.seen.uniforms.uTile.value.set(x, y);
    this.round.uniforms.uSide.value = side;
    this.round.uniforms.uKnown.value = depth ? 1 : 0;
    this.seen.uniforms.tMap.value = depth;
    for (const [surface, target] of [...(depth ? [[this.seen, this.rough]] : []), [this.round, PATCHES]]) {
      target.scissor.set(x, y, side, side);
      target.scissorTest = true;
      renderer.setRenderTarget(target);
      quad.material = surface;
      quad.render(renderer);
    }
    this.seen.uniforms.tMap.value = null;
    renderer.setRenderTarget(had);
    renderer.autoClear = auto;
  }

  dispose() {
    for (const thing of [this.rough, PATCHES, this.seen, this.round, this.quad]) thing.dispose();
  }
}
