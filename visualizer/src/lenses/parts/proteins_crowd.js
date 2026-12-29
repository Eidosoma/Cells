// Tens of thousands of proteins drawn as one thing (parts/proteins_many.js says who stands where): what the page asks of them, which
// colour each wears, how they step back, and which one the pointer meets. It takes the place of the meshes that cell_dress.js
// (ProteinsPart) makes of a few thousand, on a part of that kind, so that the page asks both the same things.

import * as THREE from "../../three.js";
import { jobTokens, jobsShow } from "./proteins.js";

const WHITE = new THREE.Color(0xffffff);
// What a press on one chooses, by its side: the cell's inside, or else the membrane, whose envelope holds all that stands beyond it. (The page names only what can be chosen.)
const INSIDE = new Set(["inside", "not known"]);

/** The colour a token of the page's palette (src/page.css) has now. */
const toned = (palette, token) => new THREE.Color(palette[token.replace(/-(.)/g, (_, letter) => letter.toUpperCase())]);

/** The nearest ball that a ray meets: `at` holds x, y, z and radius of each. Its number, or -1; `out` takes how far along the ray. */
export function firstMet(at, count, origin, way, out) {
  const { x: ox, y: oy, z: oz } = origin, { x: wx, y: wy, z: wz } = way;
  let best = Infinity, found = -1;
  for (let index = 0, o = 0; index < count; index++, o += 4) {
    const x = at[o] - ox, y = at[o + 1] - oy, z = at[o + 2] - oz, along = x * wx + y * wy + z * wz;
    const off = x * x + y * y + z * z - along * along, square = at[o + 3] * at[o + 3];
    if (off > square) continue;
    const far = along - Math.sqrt(square - off);
    if (far > 0 && far < best) (best = far), (found = index);
  }
  out.far = best;
  return found;
}

/** The part (ctx.proteins) that wears `made` (proteinsInMany): one mesh, a colour each. */
export function* crowdOn(part, made, kinds) {
  const { at, kind, count } = made, job = kinds.columns.indexOf("job"), side = kinds.columns.indexOf("side"), tokens = jobTokens(kinds), names = [...new Set(tokens.values())];
  const tokenOf = Uint8Array.from(kinds.rows, (row) => names.indexOf(tokens.get(row[job])));
  const mesh = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 0), part.worn, count), matrices = mesh.instanceMatrix.array;
  for (let index = 0; index < count; index++) {
    const o = 16 * index, radius = at[4 * index + 3];
    matrices[o] = matrices[o + 5] = matrices[o + 10] = radius;
    matrices.set([at[4 * index], at[4 * index + 1], at[4 * index + 2], 1], o + 12);
  }
  mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(3 * count).fill(1), 3);
  yield;
  // What is under the pointer, as the page's words ask for it (protein_words.js): only the one that was met.
  mesh.userData.marks = [];
  mesh.userData.met = null;
  const inverse = new THREE.Matrix4(), ray = new THREE.Ray(), out = {};
  mesh.raycast = (raycaster, hits) => {
    inverse.copy(mesh.matrixWorld).invert();
    ray.copy(raycaster.ray).applyMatrix4(inverse);
    const met = firstMet(at, count, ray.origin, ray.direction, out);
    mesh.userData.met = null;
    if (met < 0) return;
    const point = ray.at(out.far, new THREE.Vector3()).applyMatrix4(mesh.matrixWorld), distance = point.distanceTo(raycaster.ray.origin);
    if (distance < raycaster.near || distance > raycaster.far) return;
    if (mesh.userData.marks[0]?.index !== met) {
      const row = kinds.rows[kind[met]];
      mesh.userData.marks[0] = { index: met, kind: row, token: names[tokenOf[kind[met]]], held: !INSIDE.has(row[side]), position: new THREE.Vector3().fromArray(at, 4 * met), radius: at[4 * met + 3] };
    }
    mesh.userData.met = 0;
    hits.push({ distance, point, object: mesh, instanceId: met });
  };
  const own = Object.getPrototypeOf(part).colour;
  part.colour = function (palette) {
    const { meshes } = this;
    this.meshes = []; // its own colours, laid on here
    own.call(this, palette);
    this.meshes = meshes;
    const tones = names.map((token) => toned(palette, token)), colours = mesh.instanceColor.array;
    for (let index = 0; index < count; index++) (this.jobs ? tones[tokenOf[kind[index]]] : WHITE).toArray(colours, 3 * index);
    mesh.instanceColor.needsUpdate = true;
  };
  part.meshes = [mesh];
  part.add(mesh);
  return part;
}
