// Cells in a cloud (VIEWER_AND_PACKAGER.md, section 20.3): a field drawn as a see-through cloud with whole cells in it.
//
//   CloudDepth   at each frame a cloud is drawn, before the picture: the depth of what the cloud stops at, drawn alone
//                into a texture the cloud's march reads, so that the march ends there and the fog in front of it is
//                composited over it: each body's envelope (it stands for every piece of the body, which lie inside it)
//                and every other opaque thing (a slice, a level surface, the exchange's marks, a body no model draws)
//   cloudOrder   while a cloud is drawn, what is thin (threads, hairs, trails, a box's edges, the outline of what is
//                chosen) after the cloud, over it, tested against the bodies' envelopes; put back once no cloud is drawn
//
// Nothing is made at a frame but the one pass of depth: its texture is made again only where the drawing buffer's size
// changes, and what it draws is found by a walk of the picture's own groups (the body models' groups left out: their
// envelopes stand for them), put on a layer of its own for the pass with the scene's lights and taken off it after.
import * as T from "../three.js";

/** The cloud's place in the order of what is see-through: after every body's glass (its shells 6 and 7, a tint 8) and the envelopes' depth (9). */
export const CLOUD_ORDER = 9.5;
/** The order the bodies' envelopes write their depth at while a cloud is drawn: after their glass, before the cloud. */
export const ENVELOPE_ORDER = 9;
/** Added to the order of what is thin while a cloud is drawn, so that it is drawn after the cloud, over it. */
export const OVER_CLOUD = 10;
/**
 * How much cloud may lie over what stops it, at most (the picture's own, VIEWER_AND_PACKAGER.md, section 20.3): a
 * swimmer takes from the cell at its own middle, so the strongest change sits on it, and a cloud composited rightly
 * would wrap every swimmer in its own glow; the same holds for a slice or a level surface in the cloud. The legend's
 * line of what was changed to be understood says so.
 */
export const OVER_BODY = 0.35;
// What the cloud stops at, for its own pass only: a layer no other pass uses (the finish's own are 29 and 30,
// core/passes.js; a swept body's apart is 31).
const LAYER = 28;

/** Whether an object is drawn and stops the cloud: a mesh shown, not thin, of one material, opaque and writing its depth. */
export function stopsCloud(object) {
  if (!object.isMesh || !object.visible || overCloud(object)) return false;
  const material = object.material;
  if (!material || Array.isArray(material)) return false;
  return material.visible !== false && !material.transparent && material.depthWrite !== false && material.colorWrite !== false;
}

/** Whether an object is thin, drawn after the cloud and over it while one is drawn: a line, dots, or a mesh marked so. */
export function overCloud(object) {
  return Boolean(object.isLine || object.isPoints || object.userData?.thin);
}

export class CloudDepth {
  constructor(stage) {
    this.stage = stage;
    this.target = null;
    this.size = new T.Vector2();
    this.marked = [];
  }

  /** The texture of the depth drawn last (null before the first). */
  get texture() {
    return this.target?.depthTexture ?? null;
  }

  /**
   * Draw the depth of what a cloud stops at, from where the camera stands now: every opaque thing under `roots` but
   * under `apart` (the body models' groups), and `envelopes` (each body model's envelope forms, drawn for their depth
   * alone), into a texture of the drawing buffer's size. The scene's lights are drawn with it, so that no lit material
   * is set up again for a pass without them. The renderer's own target, its shadows and the camera's layers are as
   * they were after it.
   */
  draw(roots, envelopes = [], apart = []) {
    const { renderer, scene, camera } = this.stage;
    if (!renderer || !scene || !camera) return null;
    renderer.getDrawingBufferSize(this.size);
    const width = Math.max(1, this.size.x), height = Math.max(1, this.size.y);
    if (!this.target || this.target.width !== width || this.target.height !== height) {
      this.target?.dispose();
      const depthTexture = new T.DepthTexture(width, height, T.UnsignedIntType);
      this.target = new T.WebGLRenderTarget(width, height, { depthBuffer: true, depthTexture });
    }
    const marked = this.marked;
    marked.length = 0;
    const walk = (object) => {
      if (apart.includes(object)) return;
      if (stopsCloud(object)) marked.push(object);
      for (const child of object.children) walk(child);
    };
    for (const root of roots) if (root) walk(root);
    for (const object of envelopes) if (object.visible) marked.push(object);
    scene.traverse((object) => object.isLight && marked.push(object));
    for (const object of marked) object.layers.enable(LAYER);
    const before = renderer.getRenderTarget(), shadows = renderer.shadowMap.autoUpdate, autoClear = renderer.autoClear, layers = camera.layers.mask, background = scene.background;
    camera.layers.set(LAYER);
    scene.background = null;
    renderer.shadowMap.autoUpdate = false;
    renderer.autoClear = true;
    renderer.setRenderTarget(this.target);
    renderer.render(scene, camera);
    renderer.setRenderTarget(before);
    renderer.shadowMap.autoUpdate = shadows;
    renderer.autoClear = autoClear;
    scene.background = background;
    camera.layers.mask = layers;
    for (const object of marked) object.layers.disable(LAYER);
    this.drawn = marked.length; // what the pass drew, its lights among them: for a measuring tool
    marked.length = 0;
    return this.target.depthTexture;
  }

  dispose() {
    this.target?.dispose();
    this.target = null;
  }
}

/**
 * Put what is thin after the cloud (`on`), or back where it was: each line, dots or mesh marked thin under `roots` has
 * OVER_CLOUD added to its order while a cloud is drawn, and its own order again after. What is opaque is drawn before
 * everything see-through whatever its order, so a thin thing's opaque material is drawn as see-through (at its own
 * opacity, the same pixels) while a cloud is drawn, and as it was after. Returns how many were moved.
 */
export function cloudOrder(roots, on) {
  let moved = 0;
  for (const root of roots) {
    root?.traverse((object) => {
      if (!overCloud(object)) return;
      const data = object.userData, materials = [object.material].flat().filter(Boolean);
      if (on && data.orderBeforeCloud === undefined) {
        data.orderBeforeCloud = object.renderOrder;
        object.renderOrder += OVER_CLOUD;
        for (const material of materials) {
          if (material.transparent) continue;
          material.userData.opaqueBeforeCloud = true;
          material.transparent = true;
          material.needsUpdate = true;
        }
        moved += 1;
      } else if (!on && data.orderBeforeCloud !== undefined) {
        object.renderOrder = data.orderBeforeCloud;
        delete data.orderBeforeCloud;
        for (const material of materials) {
          if (!material.userData.opaqueBeforeCloud) continue;
          delete material.userData.opaqueBeforeCloud;
          material.transparent = false;
          material.needsUpdate = true;
        }
        moved += 1;
      }
    });
  }
  return moved;
}
