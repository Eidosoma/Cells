// The changing animal as a figure: the nets of its life (life_file.js), blended on the card (life_morph.js), in the very surfaces the page's bodies have
// (body_finish.js), so that at its last moment it is the adult's own figure. Nothing here is simulated.

import * as THREE from "../three.js";
import { KeyShade } from "../core/key_shade.js";
import { shadersOf } from "../core/making.js";
import { FINISH, SHADOWS } from "./body_finish.js";
import { Dress, inView, LAMPS } from "./body_parts.js";
import { readLife } from "./life_file.js";
import { Morph, weightsAt } from "./life_morph.js";
import { cutsTexture, embryoSurface, plainColours, plainSurface, skinUniforms } from "./life_skin.js";

const mix = (a, b, t) => a + (b - a) * t;

/** The nets as shapes on the card. */
export class LifeShape {
  constructor(renderer, told) {
    this.told = told;
    this.morphs = told.sets.map(({ points }) => new Morph(renderer, { points, step: told.step }));
    this.pieces = [];
    this.veins = null;
  }

  /** The nets' triangles, each with its mirrored half. */
  *nets(sets) {
    const { ball, step } = this.told, sphere = new THREE.Sphere(new THREE.Vector3(150, 12, 0), 260);
    for (let set = 0; set < sets.length; set++) {
      const { points } = this.told.sets[set], { attributes } = this.morphs[set];
      for (const { name, kind, of, index, first, whole, from = -Infinity, to = Infinity } of sets[set]) {
        const n = index.length, both = new Uint32Array(whole ? n : 2 * n);
        for (let i = 0; i < n; i += 3) {
          const [a, b, c] = [index[i] + first, index[i + 1] + first, index[i + 2] + first];
          both[i] = a; both[i + 1] = b; both[i + 2] = c;
          if (!whole) { both[n + i] = a + points; both[n + i + 1] = c + points; both[n + i + 2] = b + points; }
        }
        const geometry = new THREE.BufferGeometry();
        for (const [key, attribute] of Object.entries(attributes)) geometry.setAttribute(key, attribute);
        geometry.setIndex(new THREE.BufferAttribute(both, 1));
        geometry.boundingSphere = sphere;
        if (kind === "embryo") {
          // Where each point of the skin lay on the egg: its place at the first moment, for good.
          const birth = new Float32Array(6 * points), { egg } = this;
          for (let i = 0; i < points; i++) { const v = [egg[8 * i] * step - ball.x, egg[8 * i + 1] * step - ball.y, egg[8 * i + 2] * step], l = Math.hypot(...v) || 1; for (const [at, side] of [[3 * i, 1], [3 * (i + points), -1]]) { birth[at] = v[0] / l; birth[at + 1] = v[1] / l; birth[at + 2] = (side * v[2]) / l; } }
          geometry.setAttribute("birth", new THREE.BufferAttribute(birth, 3));
          this.egg = null;
          this.embryo = { kind, of, name, geometry, from, to };
        } else this.pieces.push({ kind, of, name, geometry, from, to });
        yield;
      }
    }
    this.triangles = this.pieces.reduce((sum, { geometry }) => sum + geometry.index.count / 3, 0);
  }

  /** The moment `s` laid out on the card. */
  lay(s, swim = null) { this.told.sets.forEach(({ keys }, i) => { if (s >= keys[0] - 0.5 && s <= keys.at(-1)) this.morphs[i].lay(weightsAt(keys, s), swim); }); }

  /** How large the animal is at a moment: millimetres from snout to vent, and how far it reaches of its own units. */
  sizeAt(s) {
    const { sizes: keys } = this.told, i = Math.max(0, Math.min(keys.length - 2, keys.findLastIndex((key) => key.s <= s))), t = Math.max(0, Math.min(1, (s - keys[i].s) / (keys[i + 1].s - keys[i].s)));
    return { mm: Math.exp(Math.log(keys[i].mm) * (1 - t) + Math.log(keys[i + 1].mm) * t), whole: keys[i].whole * (1 - t) + keys[i + 1].whole * t };
  }

  dispose() { for (const { geometry } of [...this.pieces, this.embryo ?? []].flat()) geometry.dispose(); for (const morph of this.morphs) morph.dispose(); }
}

/** A file made into a shape, as pieces of work (core/making.js); returns the shape. `onCuts(tree)`: the egg's cuts, as soon as they are read: all that it divides by. */
export function* shapeOf(renderer, buffer, told, onCuts = null) {
  const shape = new LifeShape(renderer, told), list = readLife(buffer, (set, k, bytes) => { if (!set && !k) shape.egg = new Int16Array(bytes); shape.morphs[set].key(k, bytes); }, onCuts);
  for (;;) { const { done, value } = list.next(); if (done) { shape.cuts = value.cuts; yield* shape.nets(value.sets); return shape; } yield; }
}

export class LifeFigure {
  constructor(renderer) {
    Object.assign(this, { renderer, dresses: new Map(), worn: null, shade: null, middle: new THREE.Vector3(), room: new THREE.Box3(), size: 1 });
    this.group = new THREE.Group();
    this.key = new THREE.Vector3(); this.back = new THREE.Vector3();
    this.skin = skinUniforms();
  }

  /** The pieces that make a shape ready to be shown at a level. */
  *making(shape, level, { scene, camera, toneMapping, dark }) {
    const { renderer } = this, key = `${shape.told.grain} ${level}`;
    if (!this.dresses.has(key)) {
      if (FINISH[level].shadow) this.shade ??= new KeyShade(renderer, { ...SHADOWS, strength: FINISH.film.shadow });
      const dress = new Dress(shape, level, { renderer, shade: this.shade });
      this.dresses.set(key, dress);
      // The embryo's own skin over the clear one: opaque at first, it clears as a tadpole's does.
      const body = shape.embryo, skin = embryoSurface(level, { lamps: dress.lamps, uniforms: this.skin, on: "net" });
      skin.material.envMap = dress.layers[0].material.envMap;
      dress.skin = { ...skin, mesh: Object.assign(new THREE.Mesh(body.geometry, skin.material), { renderOrder: skin.order, raycast: () => {} }), kind: "embryo", of: "embryo", geometry: body.geometry };
      dress.group.add(dress.skin.mesh);
      dress.layers.push(dress.skin);
      dress.times = new Map([body, ...shape.pieces].map(({ geometry, from, to }) => [geometry, [from, to]]));
      dress.plain = { net: plainSurface("net", {}), line: plainSurface("net", {}, { line: true }), blade: plainSurface("blade", {}), group: new THREE.Group() };
      for (const { geometry, of, name } of [body, ...shape.pieces]) if (of !== "larva") for (const which of /fin$/.test(name) ? ["blade"] : ["line", "net"]) dress.plain.group.add(Object.assign(new THREE.Mesh(geometry, dress.plain[which]), { raycast: () => {}, first: geometry === body.geometry }));
      dress.plain.group.visible = false;
      dress.group.add(dress.plain.group);
      dress.tint(dark);
      dress.skin.material.color.set(0xffffff);
      this.group.add(dress.group);
      yield;
    }
    const dress = this.dresses.get(key);
    if (dress.made) return dress;
    yield* shadersOf(renderer, [...dress.layers.map(({ mesh }) => mesh), ...dress.plain.group.children], { scene, camera, toneMapping });
    if (FINISH[level].shadow) { this.casting(dress); yield* this.shade.making(); }
    if (dress.span) yield* dress.span.making(camera);
    dress.made = true;
    return dress;
  }

  /** What throws a shadow: the solid feet and the blades, as in the adult's figure. */
  casting(dress) {
    this.cast = dress;
    this.group.updateMatrixWorld(true);
    this.fit();
    this.shade.cast(dress.layers.filter((layer) => (layer.casts && layer.of === "organ") || layer.kind === "blade").map(({ mesh }) => mesh));
  }

  fit() {
    const { room, group, shade } = this;
    room.min.set(-10, -14, -72); room.max.set(this.whole ?? 330, 46, 72);
    room.applyMatrix4(group.matrixWorld);
    shade.fit(room, this.key.lengthSq() ? this.key : new THREE.Vector3(-0.6, 0.75, 0.2));
  }

  wear(dress) {
    if (dress === this.worn) return;
    if (this.worn) this.worn.group.visible = false;
    this.worn = dress;
    if (dress) dress.group.visible = true;
  }

  /** What of it there is to see at a second of the life: `clear`, how far its skin has cleared; `larva`, how much of what lies within a tadpole;
   *  `plain`: the page's palette, where only the form is to be seen, and the picture's `size`. */
  moment(s, { clear, larva, plain = null, size = null }) {
    const { worn } = this;
    worn.plain.group.visible = this.plain = Boolean(plain);
    this.skin.uAge.value = s; this.skin.uClearing.value = clear; this.skin.uLong.value = this.whole ?? 121; this.skin.uLift.value = 0.45 * Math.min(1, Math.max(0, (s - 24) / 4));
    if (plain) { for (const which of ["net", "line", "blade"]) plainColours(worn.plain[which], plain, size); for (const mesh of worn.plain.group.children) { const [from, to] = worn.times.get(mesh.geometry); mesh.visible = mesh.first ? clear < 1 : (clear >= 1 || mesh.material === worn.plain.blade) && s > from && s < to; } }
    for (const layer of worn.layers) {
      const { mesh, material, kind, of } = layer, [from, to] = worn.times.get(layer.geometry);
      if (plain) { mesh.visible = false; continue; }
      if (kind === "embryo") { mesh.visible = clear < 1; continue; }
      const much = of === "larva" ? larva : 1;
      mesh.visible = (clear > 0 || (kind === "blade" && of === "body")) && s > from && s < to && much > 0.004; // its fins are clear from the first, round a skin still dark
      material.opacity = of === "larva" && kind === "inside" && worn.finish.takes ? mix(material.userData.base, 0.9, larva) : material.userData.base;
      material.opacity *= much;
      // At Film the glass takes some of what is behind it, by how far the eye looks through it: hardly any while there is an inside to be seen.
      const { uTakes } = material.userData.own ?? {};
      if (uTakes) { this.takes ??= new Map(); if (!this.takes.has(uTakes)) this.takes.set(uTakes, uTakes.value.x); uTakes.value.x = this.takes.get(uTakes) * mix(1, 0.1, larva); }
    }
  }

  /** Before each picture: the lamps as the eye has them, and what a level draws beside. `view`: from where it is seen; `shadows`: how much of the shadows there are. */
  before(camera, { sky, view, shadows = 1 }) {
    const { worn, shade, group } = this;
    if (!worn || !group.visible || this.plain) return;
    const { uKey, uFill, uSky, uNear, uOrgan } = worn.lamps;
    this.key.copy(inView(LAMPS.key, view)); this.back.copy(inView(LAMPS.behind, view));
    uKey.value.copy(this.key).transformDirection(camera.matrixWorldInverse);
    uFill.value.copy(this.back).transformDirection(camera.matrixWorldInverse);
    uSky.value = worn.light.sky / sky;
    uNear.value = 0;
    uOrgan.value.set(0, 0, 0, 1);
    group.updateMatrixWorld(true);
    if (worn.finish.shadow) {
      if (shadows > 0) { if (this.cast !== worn) this.casting(worn); else { this.fit(); for (const own of shade.casters.children) own.matrix.copy(group.matrixWorld), (own.matrixWorldNeedsUpdate = true); } }
      shade.uniforms.uKeyEdge.value.z = worn.finish.shadow * shadows;
      if (shadows > 0) shade.follow(camera);
    }
    worn.span?.draw(camera, group.matrixWorld, this.middle, this.size);
  }

  tint(dark) { for (const dress of this.dresses.values()) dress.tint(dark); }

  dispose() { for (const dress of this.dresses.values()) { for (const which of ["net", "line", "blade"]) dress.plain[which].dispose(); dress.dispose(); } this.dresses.clear(); this.shade?.dispose(); this.group.removeFromParent(); }
}
