// An organ in its body as a figure with surfaces: one body for both stops, the organ's and the whole's, so that the way between them is one thing seen from
// nearer and from farther. Its shape comes ready-made (body_file.js), and its surfaces from the finish of the level (body_finish.js).
//
// All that takes long is a list of pieces (core/making.js), made while the picture before it stands: what a figure is drawn with is on the card before it is
// shown. Nothing here belongs to one species, and nothing here is simulated.

import * as THREE from "../three.js";
import { makeStudio, makeWetStudio } from "../core/environment.js";
import { KeyShade } from "../core/key_shade.js";
import { shadersOf } from "../core/making.js";
import { FINISH, SHADOWS, lampsOf, surfacesOf } from "./body_finish.js";

/** The colour of the lamps, the one that lights a figure and the one behind it, at a level. */
export const TINTED = { standard: [0xffffff, 0xeaf6ff], high: [0xfff6ea, 0xdcf0ff], film: [0xffeed8, 0xa9d8f5] };

/** A figure's file as shapes on the card: `file` as `readBody` gives it. */
export class BodyShape {
  constructor(file) {
    this.file = file;
    this.pieces = file.pieces.map(({ kind, of, names, position, normal, marks, along, index }) => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(position, 3));
      geometry.setAttribute("normal", new THREE.BufferAttribute(normal, 4, true));
      geometry.setAttribute("marks", new THREE.BufferAttribute(marks, 4, true));
      if (along) geometry.setAttribute("along", new THREE.BufferAttribute(along, 2, true));
      geometry.setIndex(new THREE.BufferAttribute(index, 1));
      return { kind, of, geometry, name: names.join(", ") };
    });
    this.box = new THREE.Box3(new THREE.Vector3(...file.box.min), new THREE.Vector3(...file.box.max));
    for (const { geometry } of this.pieces) Object.assign(geometry, { boundingBox: this.box, boundingSphere: this.box.getBoundingSphere(new THREE.Sphere()) });
    this.triangles = file.pieces.reduce((sum, piece) => sum + piece.triangles, 0);
    if (file.veins) {
      const { data, wide, high, rise } = file.veins, texture = new THREE.DataTexture(data, wide, high, THREE.RedFormat);
      Object.assign(texture, { minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: true, unpackAlignment: 1, anisotropy: 4, needsUpdate: true });
      this.veins = { uVeins: { value: texture }, uVeinHigh: { value: rise * file.unit_um } };
    }
  }

  /** Its numbers sent to the card, a piece at a time: each drawn once, none of it, into a picture of one point. */
  *sending(renderer) {
    if (this.sent) return;
    const { nowhere, camera, scene, surface } = (BodyShape.post ??= { nowhere: new THREE.WebGLRenderTarget(1, 1), camera: new THREE.Camera(), scene: new THREE.Scene(), surface: new THREE.MeshBasicMaterial() });
    for (const { geometry } of this.pieces) {
      const mesh = new THREE.Mesh(geometry, surface), kept = renderer.getRenderTarget();
      mesh.frustumCulled = false;
      geometry.setDrawRange(0, 0);
      scene.add(mesh);
      renderer.setRenderTarget(nowhere);
      renderer.render(scene, camera);
      renderer.setRenderTarget(kept);
      scene.clear();
      geometry.setDrawRange(0, Infinity);
      yield;
    }
    if (this.veins) renderer.initTexture(this.veins.uVeins.value);
    this.sent = true;
  }

  dispose() {
    for (const { geometry } of this.pieces) geometry.dispose();
    this.veins?.uVeins.value.dispose();
  }
}

/** The way the eye looks through a clear body: the far faces' distances less the near ones', at most as far as what stands solid inside. In the body's own size. */
class Span {
  constructor(renderer, fronts, solids) {
    const kind = { type: THREE.HalfFloatType, format: THREE.RedFormat, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter };
    Object.assign(this, { renderer, size: new THREE.Vector2(), clears: [new THREE.Color(1000, 0, 0), new THREE.Color(0, 0, 0)], had: new THREE.Color() });
    this.stop = new THREE.WebGLRenderTarget(4, 4, { ...kind, depthBuffer: true });
    this.sum = new THREE.WebGLRenderTarget(4, 4, { ...kind, depthBuffer: false });
    this.uniforms = { uFrom: { value: 0 }, uSize: { value: 1 }, uStop: { value: this.stop.texture } };
    const vertexShader = "varying vec3 vView; void main() { vec4 v = modelViewMatrix * vec4(position, 1.0); vView = v.xyz; gl_Position = projectionMatrix * v; }";
    const solid = new THREE.ShaderMaterial({ uniforms: this.uniforms, vertexShader, fragmentShader: "varying vec3 vView; uniform float uFrom, uSize; void main() { gl_FragColor = vec4((length(vView) - uFrom) / uSize, 0.0, 0.0, 1.0); }", side: THREE.DoubleSide, toneMapped: false });
    const faces = (sign, side) => new THREE.ShaderMaterial({ uniforms: this.uniforms, vertexShader, fragmentShader: `varying vec3 vView; uniform float uFrom, uSize; uniform sampler2D uStop; void main() { gl_FragColor = vec4(${sign} * min((length(vView) - uFrom) / uSize, texelFetch(uStop, ivec2(gl_FragCoord.xy), 0).r), 0.0, 0.0, 1.0); }`, side, depthTest: false, depthWrite: false, transparent: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendEquation: THREE.AddEquation, toneMapped: false });
    this.surfaces = [solid, faces("1.0", THREE.BackSide), faces("-1.0", THREE.FrontSide)];
    this.scenes = this.surfaces.map((surface, k) => {
      const scene = new THREE.Scene();
      for (const { geometry } of k ? fronts : solids) scene.add(Object.assign(new THREE.Mesh(geometry, surface), { matrixAutoUpdate: false, frustumCulled: false }));
      scene.matrixWorldAutoUpdate = false;
      return scene;
    });
  }

  fit() {
    const { stop, sum, size } = this;
    this.renderer.getDrawingBufferSize(size);
    if (stop.width === size.x && stop.height === size.y) return;
    stop.setSize(size.x, size.y);
    sum.setSize(size.x, size.y);
  }

  *making(camera) {
    this.fit();
    for (const [k, scene] of this.scenes.entries()) yield* shadersOf(this.renderer, [...scene.children], { scene, camera, target: k ? this.sum : this.stop });
  }

  /** Drawn before each picture. `middle` and `size`: the body's, in the view's units. */
  draw(camera, world, middle, size) {
    const { renderer, uniforms, stop, sum, scenes, clears, had } = this, target = renderer.getRenderTarget(), auto = renderer.autoClear, alpha = renderer.getClearAlpha();
    this.fit();
    renderer.getClearColor(had);
    uniforms.uFrom.value = middle.distanceTo(camera.position);
    uniforms.uSize.value = size;
    for (const [k, scene] of scenes.entries()) {
      for (const mesh of scene.children) mesh.matrixWorld.copy(world);
      renderer.autoClear = k < 2;
      if (k < 2) renderer.setRenderTarget(k ? sum : stop), renderer.setClearColor(clears[k], k ? 0 : 1);
      renderer.render(scene, camera);
    }
    renderer.setRenderTarget(target);
    renderer.setClearColor(had, alpha);
    renderer.autoClear = auto;
  }

  /** Its two pictures let go, as large as the canvas: `fit` makes them that again. */
  drop() {
    for (const one of [this.stop, this.sum]) one.setSize(4, 4);
  }

  dispose() {
    for (const one of [this.stop, this.sum, ...this.surfaces]) one.dispose();
  }
}

/** A shape in the finish of a level: a group of meshes, shown or not as one. */
export class Dress {
  constructor(shape, level, { renderer, shade }) {
    Object.assign(this, { shape, level, renderer, shade, made: false, faded: null, dark: null });
    this.finish = FINISH[level];
    this.lamps = lampsOf();
    this.group = new THREE.Group();
    this.group.visible = false;
    this.layers = [];
    const studio = level === "standard" ? makeStudio(renderer) : makeWetStudio(renderer);
    for (const { kind, of, geometry, name } of shape.pieces) {
      for (const layer of surfacesOf(level, { kind, of, lamps: this.lamps, shade: this.finish.shadow ? shade : null, veins: kind === "blade" && geometry.attributes.along ? shape.veins : null })) {
        if (layer.material.isMeshStandardMaterial) layer.material.envMap = studio;
        const mesh = Object.assign(new THREE.Mesh(geometry, layer.material), { renderOrder: layer.order, name, raycast: () => {} });
        this.group.add(mesh);
        this.layers.push({ ...layer, mesh, kind, of, geometry });
      }
    }
    if (this.finish.takes) this.span = new Span(renderer, this.layers.filter((layer) => layer.spans), this.layers.filter((layer) => layer.solid));
    if (this.span) for (const { spans, material } of this.layers) if (spans) material.userData.own.uSpan.value = this.span.sum.texture;
  }

  /** By day or by night. */
  tint(dark) {
    if (dark === this.dark) return;
    this.dark = dark;
    this.light = this.finish.light[dark ? "dark" : "light"];
    const { sun, back, studio, round } = this.light, { uKeyColour, uFillColour, uRound } = this.lamps;
    uKeyColour.value.set(TINTED[this.level][0]).multiplyScalar(sun);
    uFillColour.value.set(TINTED[this.level][1]).multiplyScalar(back);
    uRound.value = round;
    for (const { material } of this.layers) {
      material.userData.dress?.(dark);
      if (material.isMeshStandardMaterial) material.envMapIntensity = studio;
    }
  }

  /** How much of it there is, 0 to 1; `clear`: and of the body's glass, where the eye is so near that nothing of the body can be told. */
  fade(much, clear = 1) {
    if (much === this.faded && clear === this.clear) return;
    Object.assign(this, { faded: much, clear });
    for (const { material, mesh, kind, of } of this.layers) {
      const glass = of === "body" && (kind === "skin" || kind === "blade");
      material.opacity = material.userData.base * much * (glass ? clear : 1);
      // Its nearest faces hide what lies behind them (body_finish.js): where cells are seen through hardly any of it, they hide those as well, and no longer count.
      if (glass) mesh.visible = clear > 0.004 && (material.colorWrite || clear === 1 || much * clear > 0.5);
    }
  }

  /** What stands solid gives way by that much of the depth's own range: it is drawn where it is, and hides nothing that lies on it aslant. */
  yieldBy(depth) {
    for (const { material, kind, of } of this.layers) if (of !== "body" || (kind !== "skin" && kind !== "blade")) Object.assign(material, { polygonOffset: depth > 0, polygonOffsetUnits: Math.round(depth * 2 ** 24) });
  }

  dispose() {
    this.group.removeFromParent();
    for (const { material } of this.layers) material.dispose();
    this.span?.dispose();
  }
}

/**
 * Where the lamps stand as the eye sees them at a stop, to its right, up and toward it: the key light at its upper left, well to the side, so that what is round is
 * seen to be; and a weak one across from it. They keep their place while the figure is turned at a stop. Where the camera goes round it on the way from the organ to
 * the whole body, they go with it, so that both stops are lit from the same side.
 */
export const LAMPS = { key: [-0.72, 0.52, 0.46], behind: [0.72, 0.1, -0.68] };
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
export const inView = ([x, y, z], { azimuth: a, polar: p }) => new THREE.Vector3(Math.cos(a), 0, -Math.sin(a)).multiplyScalar(x).addScaledVector(new THREE.Vector3(-Math.cos(p) * Math.sin(a), Math.sin(p), -Math.cos(p) * Math.cos(a)), y).addScaledVector(new THREE.Vector3(Math.sin(p) * Math.sin(a), Math.cos(p), Math.sin(p) * Math.cos(a)), z).normalize();

/** One species' figure: its group stands in the world where the sheet of cells rests on it. */
export class Figure {
  constructor(renderer) {
    Object.assign(this, { renderer, dresses: new Map(), worn: null, shade: null, left: false, size: 1, middle: new THREE.Vector3(), at: new THREE.Vector3(), organ: null });
    this.group = new THREE.Group();
    this.lit({ azimuth: 0, polar: 1 });
  }

  /** The views of its two stops: from where it is lit at each. */
  lit(organ, body = organ) {
    this.lamps = [body, organ].map((view) => ({ key: inView(LAMPS.key, view), behind: inView(LAMPS.behind, view) }));
    this.turns = this.lamps[0].key.dot(this.lamps[1].key) < 0.99; // whether the lamps go round on the way
    this.key = new THREE.Vector3();
    this.back = new THREE.Vector3();
  }

  /** `clearance`: how far under the sheet the skin lies, in micrometres. */
  place({ file, box }, clearance = 0) {
    const { x, y, z } = file.tissue_on, u = file.unit_um;
    this.group.scale.setScalar(u);
    this.group.position.set(-x * u, -y * u - clearance, -z * u);
    this.group.updateMatrixWorld(true);
    this.size = file.size * u;
    box.getCenter(this.middle).applyMatrix4(this.group.matrixWorld);
    const organ = new THREE.Box3();
    for (const { of, position } of file.press) if (of === "organ") organ.union(new THREE.Box3().setFromArray(position));
    organ.applyMatrix4(this.group.matrixWorld);
    this.organ = { middle: organ.getCenter(new THREE.Vector3()), reach: Math.max(1e-6, organ.getSize(new THREE.Vector3()).length() / 2) };
  }

  keyOf(shape, level) {
    return `${shape.file.grain} ${level}`;
  }

  dressed(shape, level) {
    const dress = this.dresses.get(this.keyOf(shape, level));
    return dress?.made ? dress : null;
  }

  /** The pieces that make a shape ready to be shown at a level: its surfaces, its numbers on the card, its shaders, its shadows. */
  *making(shape, level, { scene, camera, toneMapping, dark }) {
    const { renderer } = this, key = this.keyOf(shape, level);
    yield* shape.sending(renderer);
    if (!this.dresses.has(key)) {
      if (FINISH[level].shadow) this.shade ??= new KeyShade(renderer, { ...SHADOWS, strength: FINISH.film.shadow });
      this.place(shape, this.clearance);
      const dress = new Dress(shape, level, { renderer, shade: this.shade });
      this.dresses.set(key, dress);
      dress.tint(dark);
      this.group.add(dress.group);
      yield;
    }
    const dress = this.dresses.get(key);
    if (dress.made) return;
    yield* shadersOf(renderer, dress.layers.map(({ mesh }) => mesh), { scene, camera, toneMapping });
    if (FINISH[level].shadow && this.shade.of !== shape) {
      this.shade.of = shape;
      dress.group.updateMatrixWorld(true);
      const casts = dress.layers.filter((layer) => layer.casts && layer.of === "organ" || layer.kind === "blade"), room = new THREE.Box3();
      for (const { geometry } of casts) { const own = new THREE.Box3().setFromBufferAttribute(geometry.attributes.position); room.union(own); yield; }
      room.applyMatrix4(this.group.matrixWorld).expandByScalar(0.35 * Math.max(...room.getSize(new THREE.Vector3()).toArray()));
      Object.assign(this, { room, shaded: 1 });
      this.shade.fit(room, this.lamps[1].key);
      this.shade.cast(casts.map(({ mesh }) => mesh));
    }
    if (FINISH[level].shadow) yield* this.shade.making();
    if (dress.span) yield* dress.span.making(camera);
    dress.made = true;
  }

  /** The surfaces it is seen in from now on, or null for none. */
  wear(dress) {
    if (dress === this.worn) return;
    if (this.worn) this.worn.group.visible = false;
    this.worn = dress;
    if (dress) dress.group.visible = true;
  }

  /** Before each picture: `much` of it there is, `near` the organ (1) or the whole body (0), and the lamps as the eye has them; `back`: how far the organ stands back for the cells on it. */
  before(camera, { much, near, sky, hot = [0, 0], clear = 1, back = 0 }) {
    const { worn, shade } = this;
    this.group.visible = Boolean(worn) && much > 0.004;
    if (!this.group.visible) return;
    const { uKey, uFill, uSky, uNear, uHot, uOrgan } = worn.lamps;
    worn.fade(much, clear);
    // The sheet of cells lies level where an ear or a leaf may lean: for as long as cells are seen on it, it stands back behind them.
    const eye = this.at.setFromMatrixPosition(camera.matrixWorld).length(), { near: from, far: to } = camera;
    worn.yieldBy(back > 0 ? (((from * to) / (to - from)) * back) / (eye * (eye + back)) : 0);
    this.key.lerpVectors(this.lamps[0].key, this.lamps[1].key, near).normalize();
    this.back.lerpVectors(this.lamps[0].behind, this.lamps[1].behind, near).normalize();
    uKey.value.copy(this.key).transformDirection(camera.matrixWorldInverse);
    uFill.value.copy(this.back).transformDirection(camera.matrixWorldInverse);
    uSky.value = worn.light.sky / sky;
    uNear.value = near;
    uHot.value.set(...hot);
    const { x, y, z } = this.at.copy(this.organ.middle).applyMatrix4(camera.matrixWorldInverse);
    uOrgan.value.set(x, y, z, this.organ.reach);
    if (worn.finish.shadow) {
      shade.uniforms.uKeyEdge.value.z = worn.finish.shadow * this.shading(near);
      if (!shade.due) shade.follow(camera);
    }
    worn.span?.draw(camera, this.group.matrixWorld, this.middle, this.size);
  }

  /**
   * How much of the shadows there is, 0 to 1. Their pictures are drawn for the lamps of one stop. Where the lamps go round on the way to the other, the shadows go with the way out of the
   * one and come with the way in to the other, and are drawn anew between the two, one lamp's picture a frame.
   */
  shading(near) {
    const { shade } = this, from = near > 0.5 ? 1 : 0;
    if (this.turns && this.shaded !== from) {
      this.shaded = from;
      shade.fit(this.room, this.lamps[from].key);
    }
    if (this.left) shade.draw(), (this.left = false); // the first picture on the way back has them at once
    if (shade.due) this.redrawn ??= shade.making();
    if (this.redrawn?.next().done) this.redrawn = null;
    return shade.due ? 0 : this.turns ? smooth(0.1, 0.8, Math.abs(2 * near - 1)) : 1;
  }

  /** The lamps' pictures, let go when the view was left, as pieces: before the figure is next seen. */
  *relit() {
    yield* this.shade.making();
    this.left = false;
  }

  tint(dark) {
    for (const dress of this.dresses.values()) dress.tint(dark);
  }

  /** The view is left: what was made stays for the way back, but for its large pictures. */
  leave() {
    for (const { span } of this.dresses.values()) span?.drop();
    this.shade?.drop();
    Object.assign(this, { left: Boolean(this.shade), redrawn: null });
  }

  /** What was made for the levels above Standard, let go. */
  letGo(keep = () => false) {
    for (const [key, dress] of this.dresses) if (!keep(dress)) {
      if (dress === this.worn) this.wear(null);
      dress.dispose();
      this.dresses.delete(key);
    }
    if (this.shade && ![...this.dresses.values()].some(({ finish }) => finish.shadow)) this.shade = this.shade.dispose() ?? null;
  }

  dispose() {
    this.letGo();
    this.group.removeFromParent();
  }
}
