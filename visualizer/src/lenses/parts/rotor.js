// Ion-driven rotors: a sign of the engine's general law of a rotor that ions turn as they cross a membrane
// (cells.cycle.ion_rotary_step@1 and cells.cycle.ion_rotary_serial@1), drawn where such rotors stand in the cell shown.
// A sign, never a machine: a ring of beads set in a membrane, an axle out of it, an arrow round the axle for the way it
// turns, and one ion crossing beside the ring. No head, no hook, no filament, and no size, count or speed of any real
// motor: the laws claim none, and the panel says so.
//
// Where they stand follows what the cell holds (its file's cell.parts): in a cell with mitochondria, on the folds of
// their inner membrane, where a cell's ATP synthase stands; in a cell without, in its cell membrane, at the cut edge
// and on its surface. Never at the foot of a flagellum: the motor there is the species' scenery, with a panel of its own.
//
// A part module of the cell's builder (parts/index.js), added after the others. It draws from a stream of chance of its
// own, so it moves no other part. It reads where the mitochondria were drawn from what their module handed on. It draws
// only where the scene has the capability (a scene made before it was added draws the cell as before).

import * as THREE from "../../three.js";
import { CUT } from "../cell_layout.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { along, seeded, dots, UP } from "./geometry.js";

// The picture's choices. The sign in its own frame, its axis up (out of the membrane, toward the side the ions come
// from): the ring's radius, its beads, the axle's length, the arrow's radius, and the ion; all as shares of the ring's
// radius. Where it stands at a cell's cut edge, as angles round the cell's centre, between the parts that stand there
// (cell_layout.js, SPOT); how many stand on the rest of the membrane; and, to scale in a cell whose molecules are drawn
// as themselves, the ring's radius in nanometres.
// Which sign on the mitochondria the click checks press: the second mitochondrion's middle fold, its first face (10 signs to a mitochondrion, 2 to a fold).
const ROTOR_PROBE = 10 + 2 * 2;
export const ROTOR = { beads: 8, bead: 0.32, axle: 1.6, axleRadius: 0.2, arrow: 1.55, arrowTube: 0.09, arrowArc: 1.5 * Math.PI, ion: 0.3, edge: [1.83, 5.9], skin: 9, ringNm: 2.5 };

/**
 * The pieces of one sign in its own frame, each one geometry for every copy, so that however many signs a cell holds they
 * cost three draws: the body (the ring of beads and the axle), the arrow round the axle with its head, and the ion.
 */
function pieces() {
  const body = [];
  for (let index = 0; index < ROTOR.beads; index++) {
    const angle = (index / ROTOR.beads) * Math.PI * 2;
    body.push(new THREE.SphereGeometry(ROTOR.bead, 8, 6).translate(Math.cos(angle), 0, Math.sin(angle)));
  }
  body.push(new THREE.CylinderGeometry(ROTOR.axleRadius, ROTOR.axleRadius, ROTOR.axle, 8).translate(0, -ROTOR.axle / 2, 0));
  const below = -ROTOR.axle * 0.6; // the arrow stands round the axle, under the ring
  const end = ROTOR.arrowArc, at = new THREE.Vector3(ROTOR.arrow * Math.cos(end), below, ROTOR.arrow * Math.sin(end));
  const tangent = new THREE.Vector3(-Math.sin(end), 0, Math.cos(end));
  const head = new THREE.ConeGeometry(ROTOR.arrowTube * 3.2, ROTOR.arrowTube * 7, 10).applyMatrix4(new THREE.Matrix4().compose(at, along(tangent), new THREE.Vector3(1, 1, 1)));
  const arc = new THREE.TorusGeometry(ROTOR.arrow, ROTOR.arrowTube, 5, 28, ROTOR.arrowArc).rotateX(Math.PI / 2).translate(0, below, 0);
  const plain = (geometry) => {
    // One layout for every piece merged: positions and normals, indexed.
    for (const name of Object.keys(geometry.attributes)) if (name !== "position" && name !== "normal") geometry.deleteAttribute(name);
    return geometry;
  };
  return {
    body: mergeGeometries(body.map(plain)),
    arrow: mergeGeometries([arc, head].map(plain)),
    ion: new THREE.SphereGeometry(ROTOR.ion, 8, 6).translate(1.45, 0.1, 0),
  };
}

/** Copies of each piece for every sign: a sign is { position, axis, radius, whole } (whole: false, no arrow: a ring seen from outside). */
function signs(part, list, materials) {
  const kit = pieces(), scale = new THREE.Vector3(), matrix = new THREE.Matrix4();
  for (const [name, geometry] of Object.entries(kit)) {
    const wanted = list.filter((sign) => sign.whole || name !== "arrow");
    if (!wanted.length) continue;
    const mesh = new THREE.InstancedMesh(geometry, materials[name], wanted.length);
    wanted.forEach((sign, index) => mesh.setMatrixAt(index, matrix.compose(sign.position, along(sign.axis), scale.setScalar(sign.radius))));
    mesh.instanceMatrix.needsUpdate = true;
    part.add(mesh);
  }
}

export default {
  kind: "rotor",
  draws: ["rotor"],
  build(env) {
    const { ctx, handles, built } = env;
    const { real, fine, nm, has, parts, organelle, outline, skinAt, body, uncutSide } = env.layout;
    if (!ctx.known?.("rotor") || !has("rotor")) return {};
    const random = seeded(real ? 5203 : 5201);
    const held = organelle("mitochondria") ? built.mitochondria : null;
    const list = [], specks = [];
    const said = [];
    let anchor;
    if (held?.lying) {
      // On the folds of the three mitochondria lying open at the cut (parts/mitochondria.js): one on each face of each
      // fold, the two a little apart along it, the ring in the fold's membrane and the axle out into the matrix.
      const radius = 0.1;
      for (const { at, turn } of held.lying) {
        const frame = new THREE.Matrix4().compose(at, new THREE.Quaternion().setFromAxisAngle(UP, turn), new THREE.Vector3(1, 1, 1));
        const facing = new THREE.Matrix3().setFromMatrix4(frame);
        [-1.2, -0.6, 0, 0.6, 1.2].forEach((offset, index) => {
          const middle = index % 2 ? 0.27 : -0.27;
          for (const face of [1, -1]) {
            const position = new THREE.Vector3(offset + face * 0.075, 0.17, middle + face * 0.2).applyMatrix4(frame);
            list.push({ position, axis: new THREE.Vector3(-face, 0, 0).applyMatrix3(facing).normalize(), radius, whole: true });
          }
        });
      }
      anchor = held.lying[2].at.clone().add(new THREE.Vector3(0, 1.1, 0));
      said.push(["Where", "On the folds of the inner membrane of the three mitochondria lying open at the cut, where a cell's ATP synthase stands: each a ring set in the fold, an axle out into the matrix and an arrow round it for the way it turns, with an ion crossing beside the ring."]);
      said.push(["How large", "Enlarged, as every small part of this picture is; how many are drawn is the picture's choice."]);
    } else if (held?.placed) {
      // To scale a rotor is far too small to draw in a cell this large: dots in the mitochondria, a few along each.
      for (const one of held.placed) {
        const frame = new THREE.Matrix4().compose(one.position, one.turn, new THREE.Vector3().setScalar(one.scale));
        for (let index = 0; index < 6; index++) {
          const y = (random() - 0.5) * one.shape.length, angle = random() * Math.PI * 2;
          specks.push(new THREE.Vector3(Math.cos(angle) * one.shape.radius * 0.55, y, Math.sin(angle) * one.shape.radius * 0.55).applyMatrix4(frame));
        }
      }
      anchor = held.placed.reduce((best, one) => (one.position.y > best.y ? one.position : best), held.placed[0].position).clone().add(new THREE.Vector3(0, 0.9, 0));
      said.push(["Where", "Dots in the mitochondria, where a cell's ATP synthase stands: to scale, a rotor is far too small to draw in a cell this large. How many is the picture's choice."]);
    } else {
      // A cell without mitochondria: in its cell membrane, at the cut edge where nothing else stands, and on its surface.
      const radius = fine ? ROTOR.ringNm * nm : real ? 0.12 : 0.3;
      for (const angle of ROTOR.edge) {
        list.push({ position: outline.point(angle, 0, fine ? CUT - 0.5 * nm : CUT + radius * 0.15), axis: outline.normal(angle), radius, whole: true });
      }
      // On the rest of its membrane, below the cut: rings seen from outside, the axle within. Spread out by area; how many is the picture's choice.
      const count = fine ? Math.round(Math.max(ROTOR.skin, 4 * body.area * (1 / nm / 1000) ** 2)) : ROTOR.skin;
      for (let tries = 0, found = 0; found < count && tries < count * 60; tries++) {
        const spot = skinAt(random);
        if (spot.position.y > CUT - radius * 4) continue;
        if (list.some((sign) => sign.position.distanceTo(spot.position) < radius * 8)) continue;
        if (spot.position.distanceTo(uncutSide) < 1.6) continue; // the place the click checks press stays the membrane's, as the scenery keeps clear of it
        list.push({ position: spot.position, axis: spot.direction, radius, whole: false });
        found++;
      }
      anchor = list[0].position.clone().add(new THREE.Vector3(0, fine ? radius * 14 : real ? 0.6 : 1.2, 0));
      said.push(["Where", "In the cell membrane, where its ATP synthase stands: at the cut edge, each a ring set in the membrane, an axle into the cell and an arrow round it for the way it turns, with an ion crossing beside the ring; on the rest of the membrane, rings seen from outside."]);
      said.push(["How large", fine ? `About ${ROTOR.ringNm * 2} nm across, the picture's choice of a small rotor's size; how many is the picture's choice too.` : "Enlarged, as the membrane's other proteins are; how many are drawn is the picture's choice."]);
      if ((parts.appendages || []).some((item) => item.base)) said.push(["Not drawn", "At the foot of each flagellum stands its motor, drawn as the species' scenery with a panel of its own: Cells has no model of it."]);
    }
    if ((parts.organelles || []).includes("chloroplasts")) said.push(["Not drawn", "None is drawn on the chloroplasts, which are scenery here."]);
    const rotor = ctx.part("rotor", anchor);
    const materials = { body: rotor.material({ hue: "bioProtein", shade: -0.05, roughness: 0.35 }), arrow: rotor.material({ hue: "bioProtein", shade: -0.4, roughness: 0.45 }), ion: rotor.material({ hue: "bioIon", emissive: 0.25, roughness: 0.3 }) };
    if (list.length) signs(rotor, list, materials);
    // On the mitochondria a sign is a few pixels at the cell's stop: each stands in a body that draws nothing and that a press
    // reaches (as the machines' barrel does), a little wider than its ring.
    if (held?.lying) {
      const reach = new THREE.InstancedMesh(new THREE.SphereGeometry(1.5, 10, 8), rotor.proxyMaterial(), list.length);
      const matrix = new THREE.Matrix4(), size = new THREE.Vector3();
      list.forEach((sign, index) => reach.setMatrixAt(index, matrix.compose(sign.position, new THREE.Quaternion(), size.setScalar(sign.radius))));
      reach.instanceMatrix.needsUpdate = true;
      rotor.add(reach);
    }
    if (specks.length) rotor.add(dots(specks, rotor.points({ hue: "bioProtein", shade: -0.1, size: 2.2, opacity: 0.9 })));
    handles.structures = { ...(handles.structures || {}), rotor: said };
    // Where the click checks press it: on a bead of the first whole sign's ring, or on the first dot (cell_parts.js, probes).
    // On the mitochondria, the middle of the sign on the middle fold of the second lying at the cut (in the body a press reaches);
    // else the highest bead of the first whole sign's ring, which stands above the membrane.
    const first = held?.lying ? list[ROTOR_PROBE] : list.find((sign) => sign.whole);
    const beads = first ? Array.from({ length: ROTOR.beads }, (_, index) => { const angle = (index / ROTOR.beads) * Math.PI * 2; return first.position.clone().addScaledVector(new THREE.Vector3(Math.cos(angle), 0, Math.sin(angle)).applyQuaternion(along(first.axis)), first.radius); }) : [];
    const probe = held?.lying && first ? first.position.clone() : beads.length ? beads.reduce((best, bead) => (bead.y > best.y ? bead : best)) : specks[0] || null;
    return probe ? { rotorProbe: probe } : {};
  },
};
