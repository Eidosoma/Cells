// Cell growth, in a still picture: the cell's outline as it was a while before, drawn on the cut face inside the
// membrane, and arrows from it out to the membrane where it stands now. The engine's growth has three modes
// (cells.operator.cell_growth@1): a rod of constant radius, a sphere growing in every direction, and rates a world
// gives. So a rod's earlier outline is the same rod shorter at both ends, at the same width, with an arrow along its
// long way at each end; any other cell's is its own outline a little smaller all round, with arrows out from it. How
// much smaller is the picture's choice (GROWTH): no run of the species stands behind it, and the panel says so.
//
// A part module of the cell's builder (parts/index.js), added after the others. It takes nothing from any stream of
// chance, so it moves no other part. It draws only where the scene has the capability (a scene made before it was
// added draws the cell as before).

import * as THREE from "../../three.js";
import { CUT } from "../cell_layout.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { along } from "./geometry.js";

// The picture's choices: the earlier outline of a cell that is not a rod, as a share of its size now; a rod's, how much
// shorter it was, as a share of its length now; and where the arrows stand round a cell that is not a rod, as angles
// round its centre, between the parts that stand in its cut edge (cell_layout.js, SPOT).
export const GROWTH = { across: 0.88, rod: 0.16, arrows: [0.78, 1.82, 3.08, 4.02, 5.72] };

/** A flat ribbon along an open or closed line of level points, `width` across, facing up. */
export function ribbon(points, width, closed) {
  const left = [], right = [], count = points.length;
  for (let index = 0; index < count; index++) {
    const before = points[closed ? (index - 1 + count) % count : Math.max(0, index - 1)];
    const after = points[closed ? (index + 1) % count : Math.min(count - 1, index + 1)];
    const way = after.clone().sub(before).setY(0).normalize();
    const side = new THREE.Vector3(-way.z, 0, way.x).multiplyScalar(width / 2);
    left.push(points[index].clone().add(side));
    right.push(points[index].clone().sub(side));
  }
  const geometry = new THREE.BufferGeometry().setFromPoints([...left, ...right]);
  // Each pair of triangles wound so that it faces up, whichever way round the line runs.
  const all = [...left, ...right];
  const up = (a, b, c) => all[b].clone().sub(all[a]).cross(all[c].clone().sub(all[a])).y > 0;
  const index = [];
  for (let q = 0; q < (closed ? count : count - 1); q++) {
    const next = (q + 1) % count;
    if (up(q, count + q, next)) index.push(q, count + q, next, next, count + q, count + next);
    else index.push(q, next, count + q, next, count + next, count + q);
  }
  geometry.setIndex(index);
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute(new Array(count * 2).fill([0, 1, 0]).flat(), 3));
  return geometry;
}

/**
 * The arrows lying level on the cut face, each [from, to]: their shafts as one instanced shape and their heads as another,
 * so that however many there are they cost two draws.
 */
function arrows(list, size, material) {
  const head = (from, to) => Math.min(size * 2.2, from.distanceTo(to) * 0.55);
  const stems = new THREE.InstancedMesh(new THREE.CylinderGeometry(size * 0.28, size * 0.28, 1, 8), material, list.length);
  const tips = new THREE.InstancedMesh(new THREE.ConeGeometry(size * 0.75, 1, 14), material, list.length);
  const matrix = new THREE.Matrix4();
  list.forEach(([from, to], index) => {
    const way = to.clone().sub(from), length = way.length(), tip = head(from, to), shaft = Math.max(length - tip, length * 0.1);
    stems.setMatrixAt(index, matrix.compose(from.clone().addScaledVector(way, shaft / 2 / length), along(way), new THREE.Vector3(1, shaft, 1)));
    tips.setMatrixAt(index, matrix.compose(from.clone().addScaledVector(way, (length - tip / 2) / length), along(way), new THREE.Vector3(1, tip, 1)));
  });
  stems.instanceMatrix.needsUpdate = true;
  tips.instanceMatrix.needsUpdate = true;
  return [stems, tips];
}

export default {
  kind: "growth",
  draws: ["growth"],
  build(env) {
    const { ctx, handles } = env;
    const { real, style, has, frame, outline, cell } = env.layout;
    if (!ctx.known?.("growth") || !has("growth")) return {};
    // How large the marks are: from the wound's mark, which is a few pixels at the cell's stop in every mode (cell_layout.js).
    const size = style.wound * 0.36;
    const y = CUT + size * 0.25; // just above the cut face
    const lines = [], marks = [];
    // The arrows end at the inner edge of the membrane's band on the cut face (cell_layout.js, edgeBand), whose lipid heads stand over them.
    const shy = style.band * 0.72 + size * 0.6;
    const half = outline.radius(Math.PI / 2); // a rod's half width where the cut passes
    const reach = [outline.radius(0), outline.radius(Math.PI)]; // how far it reaches from its centre along its long way, each way
    const rod = cell.shape.kind === "capsule" && Math.abs(reach[0] - reach[1]) < 1e-6 && reach[0] > half * 1.2;
    let says;
    if (rod) {
      // The same rod, shorter at both ends at the same width: its round ends drawn where they were, inside the ends it has now.
      const a = reach[0] - half, now = a + half, was = a - Math.min(a, now * GROWTH.rod);
      for (const end of [1, -1]) {
        const arc = [];
        for (let step = 0; step <= 24; step++) {
          const facing = -Math.PI / 2 + (Math.PI * step) / 24;
          arc.push(new THREE.Vector3(end * (was + half * Math.cos(facing)), y, half * Math.sin(facing)));
        }
        lines.push({ points: arc, closed: false });
        marks.push([new THREE.Vector3(end * (was + half) + end * size * 0.3, y, 0), new THREE.Vector3(end * (now - shy), y, 0)]);
      }
      says = `The rod as it was a while before: ${Math.round(GROWTH.rod * 100)}% shorter at the same width, its ends drawn inside the ends it has now, with an arrow at each end. How much shorter is the picture's choice: no run of this cell stands behind it.`;
    } else {
      // Its own outline, a little smaller all round, and arrows out from it to just inside the membrane.
      lines.push({ points: outline.ring(0, y, 16).map((point) => point.clone().setY(0).multiplyScalar(GROWTH.across).setY(y)), closed: true });
      for (const angle of GROWTH.arrows) {
        const start = outline.point(angle, 0, y).setY(0).multiplyScalar(GROWTH.across).setY(y);
        marks.push([start, outline.point(angle, -shy, y)]);
      }
      says = `The cell's outline as it was a while before, ${Math.round((1 - GROWTH.across) * 100)}% smaller across, drawn inside the membrane, with arrows out to where the membrane stands now. How much smaller is the picture's choice: no run of this cell stands behind it.`;
    }
    const growth = ctx.part("growth", marks[0][1].clone().add(new THREE.Vector3(0, real ? size * 6 : 1.2, 0)));
    // The earlier outline, one shape however many pieces it has (a rod's two ends), and the arrows: three draws.
    const line = mergeGeometries(lines.map(({ points, closed }) => ribbon(points, size * 0.42, closed)));
    growth.add(new THREE.Mesh(line, growth.material({ hue: "bioMembrane", shade: -0.18, roughness: 0.5, side: THREE.DoubleSide })));
    growth.add(...arrows(marks, size, growth.material({ hue: "bioMembrane", shade: -0.32, roughness: 0.45 })));
    // What the panel says was drawn (cell.js, structural: "As drawn").
    handles.structures = { ...(handles.structures || {}), growth: [["Growing", says], ["Dividing", "The split in two when a cell reaches a size is not drawn here: Cell division draws the line along which a cell divides."]] };
    // Where the click checks press it: on the first arrow's head (cell_parts.js, probes).
    const [from, to] = marks[0];
    return { growthProbe: to.clone().lerp(from, Math.min(0.5, (size * 1.1) / from.distanceTo(to))) };
  },
};
