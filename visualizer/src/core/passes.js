// The finishing passes: contact shade, and bloom for flux. They are laid over the picture
// the renderer has just drawn; the picture itself is drawn straight to the screen exactly
// as before, so glass blends as it always did and the screen's own smoothing of edges
// stays. A view that asks for neither pays nothing: nothing here runs.
//
// Both are three.js r170's own passes, kept here (MIT; core/settled), for later versions have
// dropped the one and changed the other:
//   GTAOPass         ground-truth ambient occlusion, with its Poisson denoise
//   UnrealBloomPass  a chain of blurs at falling sizes
//
// Contact shade: the solid parts are drawn once more, small, as their facing and their
// depth; from that the pass works out how closed in each point is; and the result is
// multiplied onto the screen. Glass takes no part: only what is solid darkens and is
// darkened. A part that is cut open is cut here too, by its own material's cut.
//
// Bloom: what was marked with glow() is drawn once more, on black, where no solid part lies in
// front of it; the pass blurs it; the blur is added onto the screen. So only what was marked
// shines, never the highlights of the scene, and never through a solid part. Off unless asked
// for. Where contact shade is on, its picture already holds the solid parts' depth, drawn by the
// same camera in the same frame: the marked things are drawn against that depth, and the solid
// parts are not drawn a second time (the cost of a frame with flux, 16 November 2026: that
// second drawing was about a fifth of the frame on the card). Without contact shade, the solid
// parts are drawn black in front of the marked things, as before.
// A marked thing is drawn there without the scene's lamps: an unlit material shines by its
// own colour, a lit one by the light it gives off itself and by its surroundings. How
// bright it is there is how much it glows; `floor` leaves out what is dimmer than that.
//
// Neither extra picture is lit, and three.js must not take it for the lit scene with its lamps put out: it would then set
// up every lit surface again in every picture (`bare`, and `tellChanged` for what that hid).

import * as THREE from "../three.js";
import { GTAOPass, generatePdSamplePointInitializer } from "./settled/contact.js";
import { UnrealBloomPass } from "./settled/glow.js";
import { FineShade } from "./fine_shade.js";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";
import { asIf, sheetOf, shadersOf } from "./making.js";

// Layers used only while the extra pictures are drawn; no camera looks at them otherwise.
const SOLIDS = 29, GLOW = 30;
const NO_CUT = {}; // the key for materials that are not cut

// What of a lit surface three.js writes into its shader (WebGLPrograms, getParameters and getProgramCacheKey) and does not look at before it draws with the
// shader it has (WebGLRenderer, setProgram): a view that changes one of them is to say so (`needsUpdate`), or `tellChanged` finds it. What three.js does look
// at itself (lamps, cuts, fog, surroundings, light's curve, colours out, copies, colours and bends of the shape) is not here. tests/look.test.mjs reads
// three.js's own text and fails where another version reads another thing.
export const IN_SHADER = {
  /** Compared as they are. */
  whole: ["transparent", "side", "forceSinglePass", "blending", "alphaToCoverage", "alphaHash", "premultipliedAlpha", "dithering", "vertexColors", "flatShading", "wireframe", "fog", "clipIntersection", "combine", "normalMapType", "precision", "vertexShader", "fragmentShader", "onBeforeCompile"],
  /** Pictures laid on it: which one, and by which of the shape's places. */
  maps: [
    "envMap", "map", "alphaMap", "lightMap", "aoMap", "bumpMap", "normalMap", "displacementMap", "emissiveMap", "metalnessMap", "roughnessMap", "specularMap", "specularColorMap", "specularIntensityMap", "gradientMap",
    "clearcoatMap", "clearcoatNormalMap", "clearcoatRoughnessMap", "iridescenceMap", "iridescenceThicknessMap", "sheenColorMap", "sheenRoughnessMap", "transmissionMap", "thicknessMap", "anisotropyMap", "diffuseRoughnessMap",
  ],
  /** Numbers of which only counts whether they are above nothing. */
  above: ["alphaTest", "clearcoat", "transmission", "sheen", "iridescence", "anisotropy", "dispersion", "diffuseRoughness", "retroreflectivity"],
};
/** The word three.js tells a surface's own shader by where the surface gives none: the text of `onBeforeCompile`, which is compared as it is. */
const NO_WORD = THREE.Material.prototype.customProgramCacheKey;
/** Whether the scene's lamps fall on a surface: three.js's own list (WebGLRenderer, materialNeedsLights). */
const lit = (material) => material.isMeshStandardMaterial || material.isMeshLambertMaterial || material.isMeshPhongMaterial || material.isMeshToonMaterial || material.isShadowMaterial || (material.isShaderMaterial && material.lights === true);

/**
 * Whether a mesh's material is a solid surface now: one that takes part in contact shade
 * and hides a glow behind it. Glass, sketches, dots and lines do not; nor does a part
 * while it is faded or dimmed, or one that says it stays out (`userData.noContact`; `noContact` of its own, where it shares its marks with the surface under it).
 */
export function solid(material) {
  if (!material || Array.isArray(material)) return false;
  if (material.visible === false || material.colorWrite === false || material.wireframe) return false;
  const data = material.userData || {};
  if (data.sketch || data.noContact || material.noContact) return false;
  const meant = data.solidDepth ?? material.depthWrite; // whether it was made to hide what lies behind it
  return Boolean(meant) && material.opacity >= 0.7;
}

/** One stand-in material for each cut, side and shading a solid part can have. */
class StandIns {
  constructor(make) {
    this.make = make;
    this.byCut = new WeakMap();
  }

  /**
   * `corners`: a part cut by a corner (only what lies beyond all of its planes is taken away: `clipIntersection`, the nucleus's opening)
   * is cut by that corner here too. Without it such a part is taken away beyond any one plane, so that three quarters of the
   * nucleus's envelope are missing from the contact picture and what lies within is shaded on it. Standard keeps that, for
   * its picture is not to change; every level above it asks for the corner (stage.js, applyLook).
   */
  for(material, corners = false) {
    const cut = material.clippingPlanes || NO_CUT, corner = Boolean(corners && material.clippingPlanes && material.clipIntersection);
    let found = this.byCut.get(cut);
    if (!found) this.byCut.set(cut, (found = new Map()));
    const key = `${material.side}|${material.flatShading ? 1 : 0}${corner ? "|corner" : ""}`;
    if (!found.has(key)) {
      const made = this.make();
      made.side = material.side;
      made.flatShading = Boolean(material.flatShading);
      made.clippingPlanes = material.clippingPlanes || null;
      made.clipIntersection = corner;
      found.set(key, made);
    }
    return found.get(key);
  }
}

export class Finish {
  constructor(renderer) {
    this.renderer = renderer;
    this.width = 1; // of the page, in its own pixels
    this.height = 1;
    // Contact shade. `size` is how many of the page's pixels one of its own stands for, each way
    // (1 or 0.5; 0 is off); `reach` is how far a part closes another in, in the scene's units,
    // and also how far behind a point a thing may lie and still shade it: what is farther is
    // another part in front, not a part touching. `strength` is how much of the shade is laid
    // over the picture (0 to 1), `power` how much the shade is deepened first (1 is as worked out).
    // `samples` is how many places round a point are looked at, and how many the smoothing after it takes. `corners`: whether
    // a part cut by a corner is cut by it here too (StandIns). `shared`: worked out by neighbours between them (core/fine_shade.js), where this browser can.
    this.contact = { size: 0, strength: 0.6, reach: 1, power: 1, samples: 12, shared: false, corners: false, pass: null, fine: null, picture: null, deep: false, sized: "" };
    // Bloom. Off at 0. `radius` and `floor` are the pass's own: how wide the glow spreads,
    // and how bright a marked thing must be to shine at all.
    // `shared`: draw the marked things over the contact shade's depth where it is on (false draws the solid parts
    // again, the way it was before 16 November 2026; kept so that the two can be measured side by side).
    this.bloom = { strength: 0, radius: 0.55, floor: 0, pass: null, picture: null, sized: "", over: null, overFor: null, shared: true };
    this.sources = new Set();
    this.bares = new WeakMap(); // a scene's other name, under which it is drawn without its lamps (`bare`)
    this.known = new WeakMap(); // what each lit surface's shader was made of at the last picture (`tellChanged`)
    this.spares = new Map(); // the contact pass's shaders for another number of samples, held by a surface of their own (`making`)
    this.facing = new StandIns(() => new THREE.MeshNormalMaterial({ blending: THREE.NoBlending }));
    this.dark = new StandIns(() => new THREE.MeshBasicMaterial({ color: 0x000000, toneMapped: false }));
    this.swapped = [];
    this.clear = new THREE.Color();
    this.ready = { contact: false, bloom: false };
  }

  get active() {
    return this.contact.size > 0 || this.bloom.strength > 0;
  }

  setSize(width, height) {
    this.width = Math.max(1, Math.round(width));
    this.height = Math.max(1, Math.round(height));
  }

  /** Contact shade at this size (1, 0.5, or 0 for off), reaching this far in the scene's units. */
  setContact(size, { reach, strength, power, samples, shared, corners } = {}) {
    this.contact.size = size > 0 ? size : 0;
    if (reach !== undefined) this.contact.reach = reach;
    if (strength !== undefined) this.contact.strength = strength;
    if (power !== undefined) this.contact.power = power;
    if (samples !== undefined) this.contact.samples = samples;
    if (shared !== undefined) this.contact.shared = shared;
    if (corners !== undefined) this.contact.corners = corners;
    if (!this.active) this.known = new WeakMap();
  }

  /** Bloom at this strength; 0 switches it off. */
  setBloom(strength, { radius, floor } = {}) {
    this.bloom.strength = strength > 0 ? strength : 0;
    if (radius !== undefined) this.bloom.radius = radius;
    if (floor !== undefined) this.bloom.floor = floor;
    if (!this.active) this.known = new WeakMap();
  }

  /** Mark an object, with all it holds, as something the bloom shines from; or unmark it. */
  glow(object, on = true) {
    if (on) this.sources.add(object);
    else this.sources.delete(object);
  }

  // ------------------------------------------------------------ the extra pictures

  /**
   * The scene under another name, for the pictures its lamps do not light. three.js keeps the lamps it found in a scene by the scene it is handed,
   * and when they are others than at the last drawing it sets up every lit surface again, one by one, before it draws with it. Drawn under its own
   * name both ways, without its lamps and then with them, the scene had this done to all of it in every picture (28 December 2026: 77
   * surfaces of the human cell, about 1 ms of the processor's time of 4 to 7). Under two names it stays set up. It holds nothing of its own: what is read from it, and the one
   * thing three.js writes to it, are the scene's. A lit thing that is marked to glow is drawn under both names: three.js numbers the changes of all scenes' lamps
   * in one row, so it sees each time that they are others, and wires that thing anew as it always did.
   */
  bare(scene) {
    if (!this.bares.has(scene)) {
      const own = { get: () => scene.matrixWorldNeedsUpdate, set: (value) => (scene.matrixWorldNeedsUpdate = value) };
      this.bares.set(scene, Object.create(scene, { matrixWorldNeedsUpdate: own }));
    }
    return this.bares.get(scene);
  }

  /**
   * Tells three.js of every lit surface whose shader is to be another than at the last picture. Views change such things without saying so (a part
   * that fades becomes one that is seen through), and three.js draws on with the shader it has. While it set every surface up again in every picture
   * that went right by itself; now it is asked for here, where something did change. A surface not seen before is told of too.
   */
  tellChanged(scene) {
    const { known } = this, { type, enabled } = this.renderer.shadowMap;
    const look = (material) => {
      if (!material || !lit(material)) return;
      let had = known.get(material), at = 0, changed = !had;
      if (!had) known.set(material, (had = []));
      const now = (value) => {
        if (had[at] !== value) (had[at] = value), (changed = true);
        at += 1;
      };
      now(type);
      now(enabled);
      for (const name of IN_SHADER.whole) now(material[name]);
      for (const name of IN_SHADER.maps) {
        const map = material[name];
        now(map);
        now(map?.channel);
      }
      for (const name of IN_SHADER.above) now(material[name] > 0);
      now(material.customProgramCacheKey === NO_WORD ? null : material.customProgramCacheKey());
      let defines = "";
      for (const name in material.defines) defines += `${name}=${material.defines[name]} `;
      now(defines);
      if (changed) material.needsUpdate = true;
    };
    scene.traverseVisible(({ material }) => (Array.isArray(material) ? material.forEach(look) : look(material)));
  }

  /**
   * Draw the scene once more into `picture`, each visible thing as `as(object)` says: a
   * material to stand in for its own, true for its own, or null to leave it out. With
   * `keepDepth` the picture's depth is kept as it is (only its colour is cleared), so that
   * what is drawn is hidden where a depth already there lies in front of it.
   */
  redraw(scene, camera, picture, layer, as, colour, alpha, keepDepth = false) {
    const { renderer, swapped } = this;
    swapped.length = 0;
    scene.traverseVisible((object) => {
      if (!(object.isMesh || object.isPoints || object.isLine || object.isSprite)) return;
      const stand = as(object);
      if (!stand) {
        object.layers.disable(layer);
        return;
      }
      object.layers.enable(layer);
      if (stand !== true) {
        swapped.push(object, object.material);
        object.material = stand;
      }
    });
    const mask = camera.layers.mask, auto = renderer.autoClear, shadows = renderer.shadowMap.autoUpdate;
    renderer.getClearColor(this.clear);
    const clearAlpha = renderer.getClearAlpha();
    camera.layers.set(layer);
    renderer.shadowMap.autoUpdate = false;
    renderer.setRenderTarget(picture);
    renderer.setClearColor(colour, alpha);
    if (keepDepth) {
      renderer.autoClear = false;
      renderer.clear(true, false, false);
    } else renderer.autoClear = true;
    renderer.render(this.bare(scene), camera);
    renderer.autoClear = auto;
    renderer.setClearColor(this.clear, clearAlpha);
    renderer.shadowMap.autoUpdate = shadows;
    camera.layers.mask = mask;
    for (let index = 0; index < swapped.length; index += 2) swapped[index].material = swapped[index + 1];
    swapped.length = 0;
  }

  /** The solid parts' picture, of so many pixels: their facing, with their depth. */
  solids(width, height) {
    const { contact } = this;
    if (!contact.picture) {
      const depth = new THREE.DepthTexture(width, height);
      depth.format = THREE.DepthStencilFormat;
      depth.type = THREE.UnsignedInt248Type;
      contact.picture = new THREE.WebGLRenderTarget(width, height, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, type: THREE.HalfFloatType, depthTexture: depth });
    }
    return contact.picture;
  }

  /** The shade worked out by neighbours between them (core/fine_shade.js). */
  finePass(camera) {
    const { contact } = this, side = (length) => Math.max(2, Math.round(length * contact.size)), width = side(this.width), height = side(this.height);
    const picture = this.solids(width, height), sized = `${width}x${height} shared`;
    contact.fine ??= new FineShade(picture);
    if (contact.sized !== sized) {
      picture.setSize(width, height);
      contact.fine.setSize(width, height);
      contact.sized = sized;
    }
    contact.fine.set(camera, contact);
    return contact.fine;
  }

  contactPass(scene, camera) {
    const contact = this.contact;
    const width = Math.max(2, Math.round(this.width * contact.size)), height = Math.max(2, Math.round(this.height * contact.size));
    if (!contact.pass) {
      const depth = this.solids(width, height).depthTexture;
      contact.pass = new GTAOPass(camera, width, height, depth, contact.picture.texture); // facing and depth come from the picture drawn here
      contact.pass.blendMaterial.toneMapped = false; // a shade, no light: one shader, whatever curve the picture has
      contact.pass.updateGtaoMaterial({ distanceExponent: 1.4, distanceFallOff: 1, samples: 12, screenSpaceRadius: false });
      contact.pass.updatePdMaterial({ lumaPhi: 10, normalPhi: 3, radius: 6, radiusExponent: 2, rings: 2, samples: 12 });
      contact.sized = "";
    }
    const sized = `${width}x${height}`;
    if (contact.sized !== sized) {
      contact.picture.setSize(width, height);
      contact.pass.setSize(width, height);
      contact.sized = sized;
    }
    contact.pass.camera = camera;
    // What follows the scene's scale is set for each frame: these are plain numbers to the pass, no new shader.
    // (The number of samples is part of the shader: it is made again only where a quality level asks for another.)
    if (contact.pass.gtaoMaterial.defines.SAMPLES !== contact.samples) {
      contact.pass.updateGtaoMaterial({ samples: contact.samples });
      contact.pass.updatePdMaterial({ samples: contact.samples });
    }
    contact.pass.updateGtaoMaterial({ radius: contact.reach, thickness: contact.reach, scale: contact.power });
    contact.pass.updatePdMaterial({ depthPhi: 2 * contact.reach }); // the smoothing stays on one surface
    return contact.pass;
  }

  /**
   * What contact shade needs at another level, as pieces (core/making.js): its shaders for so many samples, and those for the parts a corner
   * cuts. Only where it is on already: else it is made with its first picture. A page opened at one level may never have drawn the shade another
   * level has: whichever is asked for is begun here.
   */
  *making(scene, camera, { samples, shared, corners, shadows }) {
    const { renderer, contact, spares } = this, { picture } = contact;
    if (!picture || !(contact.size > 0)) return;
    const solids = [];
    scene.traverseVisible((object) => object.isMesh && solid(object.material) && solids.push(asIf(object, this.facing.for(object.material, corners))));
    yield* shadersOf(renderer, solids, { scene: new THREE.Scene(), camera, target: picture, shadows }); // no light falls on them there (`redraw`)
    if (shared && FineShade.can(renderer)) return yield* (contact.fine ??= new FineShade(picture)).making(renderer, samples, { camera, shadows });
    const had = contact.pass, pass = had ?? this.contactPass(scene, camera);
    if (!had) yield* shadersOf(renderer, [sheetOf(pass.blendMaterial)], { scene: sheetOf(pass.blendMaterial), camera, target: null, shadows });
    const places = { SAMPLE_VECTORS: generatePdSamplePointInitializer(samples, pass.pdRings, pass.pdRadiusExponent) }; // where the smoothing looks, written into its shader
    for (const [name, own, target, more] of [["shade", pass.gtaoMaterial, pass.gtaoRenderTarget], ["smoothing", pass.pdMaterial, pass.pdRenderTarget, places]]) {
      const key = `${name} ${samples}`;
      if (own.defines.SAMPLES === samples || spares.has(key)) continue;
      const { uniforms, vertexShader, fragmentShader, blending, depthTest, depthWrite } = own, spare = new THREE.ShaderMaterial({ defines: { ...own.defines, SAMPLES: samples, ...more }, vertexShader, fragmentShader, blending, depthTest, depthWrite });
      spare.uniforms = uniforms; // the pass's own: nothing is drawn with this surface
      spares.set(key, spare);
      const quad = sheetOf(spare);
      yield* shadersOf(renderer, [quad], { scene: quad, camera, target, shadows });
    }
  }

  /**
   * The picture the marked things are drawn into over the contact shade's depth: the contact
   * picture's size, its depth texture shared (nothing drawn here writes depth: the marks do
   * not, and the solid parts are not drawn). Made again when the contact picture changes.
   */
  overContact() {
    const bloom = this.bloom, contact = this.contact.picture;
    const key = contact ? `${contact.width}x${contact.height}` : null;
    if (bloom.over && bloom.overFor === contact && bloom.overKey === key) return bloom.over;
    bloom.over?.dispose();
    bloom.over = new THREE.WebGLRenderTarget(contact.width, contact.height, { type: THREE.HalfFloatType, depthBuffer: true, stencilBuffer: true, depthTexture: contact.depthTexture });
    bloom.overFor = contact;
    bloom.overKey = key;
    return bloom.over;
  }

  bloomPass(size = null) {
    const bloom = this.bloom;
    const width = Math.max(2, size ? size.width : this.width), height = Math.max(2, size ? size.height : this.height);
    if (!bloom.pass) {
      bloom.picture = new THREE.WebGLRenderTarget(width, height, { type: THREE.HalfFloatType });
      bloom.pass = new UnrealBloomPass(new THREE.Vector2(width, height), bloom.strength, bloom.radius, bloom.floor);
      // The blur alone is added onto the screen: as light, and as a little cover, so that it shows on a pale page too.
      this.add = new FullScreenQuad(
        new THREE.ShaderMaterial({
          uniforms: { tDiffuse: { value: null } },
          vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
          fragmentShader: [
            "uniform sampler2D tDiffuse; varying vec2 vUv;",
            "void main() {",
            "  vec3 glow = texture2D(tDiffuse, vUv).rgb;",
            "  gl_FragColor = vec4(glow, clamp(dot(glow, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0));",
            "  #include <colorspace_fragment>",
            "}",
          ].join("\n"),
          blending: THREE.CustomBlending,
          blendEquation: THREE.AddEquation,
          blendSrc: THREE.OneFactor,
          blendDst: THREE.OneFactor,
          blendSrcAlpha: THREE.OneFactor,
          blendDstAlpha: THREE.OneFactor,
          depthTest: false,
          depthWrite: false,
          transparent: true,
          toneMapped: false,
        })
      );
      bloom.sized = "";
    }
    const sized = `${width}x${height}`;
    if (bloom.sized !== sized) {
      bloom.picture.setSize(width, height);
      bloom.pass.setSize(width, height);
      bloom.sized = sized;
    }
    bloom.pass.strength = bloom.strength;
    bloom.pass.radius = bloom.radius;
    bloom.pass.threshold = bloom.floor;
    return bloom.pass;
  }

  /** Whether an object is, or stands under, something marked to glow. */
  shines(object) {
    for (let node = object; node; node = node.parent) if (this.sources.has(node)) return true;
    return false;
  }

  // ------------------------------------------------------------ a frame

  /** Before the picture is drawn: work out the contact shade and the glow, each in a picture of its own. */
  before(scene, camera) {
    const { renderer } = this;
    this.ready.contact = this.ready.bloom = false;
    if (this.contact.size > 0 || (this.bloom.strength > 0 && this.sources.size)) this.tellChanged(scene);
    else this.known = new WeakMap(); // the picture is drawn alone: what its surfaces were told by then is not known here
    if (this.contact.size > 0) {
      const pass = this.contact.shared && FineShade.can(renderer) ? this.finePass(camera) : this.contactPass(scene, camera);
      this.contact.deep = true;
      this.redraw(scene, camera, this.contact.picture, SOLIDS, (object) => {
        if (!object.isMesh || !solid(object.material)) return null;
        this.contact.deep &&= object.material.depthWrite;
        return this.facing.for(object.material, this.contact.corners);
      }, 0x7777ff, 1);
      if (pass === this.contact.fine) pass.render(renderer, this.contact.strength);
      else pass.render(renderer, null, null);
      this.ready.contact = pass;
    }
    if (this.bloom.strength > 0 && this.sources.size) {
      if (this.ready.contact && this.bloom.shared) {
        // The solid parts' depth is in the contact picture: the marked things alone are drawn, against it.
        const over = this.overContact();
        const pass = this.bloomPass(over);
        this.redraw(scene, camera, over, GLOW, (object) => (this.shines(object) ? true : null), 0x000000, 0, true);
        pass.render(renderer, null, over, 0, false);
      } else {
        const pass = this.bloomPass();
        this.redraw(scene, camera, this.bloom.picture, GLOW, (object) => (this.shines(object) ? true : object.isMesh && solid(object.material) ? this.dark.for(object.material, this.contact.corners) : null), 0x000000, 0);
        pass.render(renderer, null, this.bloom.picture, 0, false);
      }
      this.ready.bloom = true;
    }
    renderer.setRenderTarget(null);
  }

  /** After the picture is drawn: lay the contact shade and the glow over it. `some`: over a picture drawn partly (core/partly.js), whose depth is "nearest" wherever nothing was drawn anew: there the shade lies already. */
  after(some = false) {
    const { renderer } = this;
    const auto = renderer.autoClear;
    renderer.setRenderTarget(null);
    renderer.autoClear = false;
    if (this.ready.contact && this.ready.contact === this.contact.fine) this.contact.fine.lay(renderer, this.contact.deep);
    else if (this.ready.contact) {
      const pass = this.contact.pass;
      // The pass's own way of laying its shade over a picture: the picture times the shade, its cover kept.
      pass.blendMaterial.uniforms.intensity.value = this.contact.strength;
      pass.blendMaterial.uniforms.tDiffuse.value = pass.pdRenderTarget.texture;
      Object.assign(pass.blendMaterial, { depthTest: some, depthFunc: some ? THREE.LessDepth : THREE.LessEqualDepth }); // the sheet it is laid with is itself "nearest"
      pass.fsQuad.material = pass.blendMaterial;
      pass.fsQuad.render(renderer);
    }
    if (this.ready.bloom) {
      this.add.material.uniforms.tDiffuse.value = this.bloom.pass.renderTargetsHorizontal[0].texture;
      this.add.render(renderer);
    }
    renderer.autoClear = auto;
  }

  dispose() {
    this.contact.pass?.dispose();
    this.contact.fine?.dispose();
    for (const spare of this.spares.values()) spare.dispose();
    this.contact.picture?.dispose();
    this.contact.picture?.depthTexture?.dispose();
    this.bloom.pass?.dispose();
    this.bloom.picture?.dispose();
    this.bloom.over?.dispose();
    this.add?.material.dispose();
    this.add?.dispose();
  }
}
