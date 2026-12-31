// Geometry for the cell lens: the cell (buildCell, which calls the part modules in parts/)
// and the close-up of its membrane (buildMolecules); its sheet is built in sheet_parts.js.
// Every shape built here or in a part module is either bound to a capability
// from the scene file (through ctx.part) or is neutral illustration (ctx.neutral).
// Nothing is drawn that looks like a capability without being one.
//
// Some materials ask for part of the resting look (core/look.js): `thin` lets a little light
// through a part's thin edges, `texture` gives a surface its grain, folds or pores, `shimmer`
// marks the membrane, and `drift` lets a crowd jostle about its places. All four are
// scenery: no data stands behind a fold, a pore or a jostle, and none is drawn where the
// look is plain.
//
// A new kind of scenery (an appendage, say) is built in a part module as the wall and the vesicles are:
// with ctx.neutral(...) where no capability stands behind it, with ctx.part(name) and its
// material(...) where one does. A solid shape (opaque, or nearly) takes part in contact shade
// by itself; `contact: false` keeps it out, which suits what is thin or cut open. A crowd of
// copies may ask for `drift`. What moves with a direction is not scenery: see animate() in cell.js.
//
// Nothing here belongs to one species. A cell's shape, what it holds and which
// capabilities have a place in it come from the species shown (schema/SPECIES.md,
// schema/SPECIES_SHAPES.md). The cell is built in a frame of its own (shapes.js), in which
// it is always about as wide as the reference cell this layout was drawn for; the lens
// scales the whole to the size the species gives. In that frame 1 is one micrometre for a
// cell about 20 µm across.
//
// A cell that has neighbours (a species with a tissue level) is drawn as one cell of a
// layer: its neighbours stand round it, and under the layer lies a thin plate. Those, and
// the outline of the part cut away, are scenery.
// Two size modes share one layout:
//   schematic  parts enlarged and few, so each can be seen (like a textbook cutaway);
//   real       sizes and numbers nearer a real cell; what is too small to see at this
//              zoom is drawn as dots, and appears as shapes when the camera comes close.
// Every cell is drawn in both modes. In the schematic picture a small cell is the layout scaled
// down to its own size, so its membranes, membrane proteins, ions and small molecules are enlarged
// the more the larger the cell (in E. coli a membrane is drawn about five times as thick as it is).
// To scale, a part is worked out in nanometres and drawn as a shape where it covers two pixels at
// the cell's stop (cell_layout.js): a bacterium's membranes, proteins and ribosomes are then shapes
// at their own sizes, its ions and small molecules dots, and its crowd of proteins and chromosome
// are drawn in a slab under the cut (parts/cytoplasm.js, cell_structures.js).
//
// The layout (cell_layout.js) holds where every part stands and the one stream of chance the
// parts draw from, in a fixed order; the small pieces of geometry are in parts/geometry.js.

import * as THREE from "../three.js";
import { REF } from "./shapes.js";
import { CUT, SPOT, beadStep, makeLayout, CHANNEL, PUMP, closeUpAngle, whole } from "./cell_layout.js";
import { seeded, turnY, instanced, dots } from "./parts/geometry.js";
import { CELL_PARTS } from "./parts/index.js";

// The layer's packing in the frame: six-sided, this far from a cell's centre to a corner.
export const HEX = { radius: REF.radius };
export const R = 10; // about half the cell's width
export { CUT, seeded };

/**
 * Builds one cell in the given size mode, from what the species says of it:
 *   cell.shape       its shape (schema/SPECIES_SHAPES.md)
 *   cell.parts       what it holds: a nucleus, organelles, a free chromosome, ribosomes
 *   cell.has(part)   whether the capability drawn at that part has a place in this cell
 *   cell.neighbours  whether it stands in a layer, with neighbours round it
 *   cell.notes       what the picture says in words beside it
 * Returns handles the lens animates, the points the input check clicks, and the cell's frame.
 *
 * The cell is drawn by its part modules (parts/index.js), each called once, in the registry's
 * order, with the same layout and so the same stream of chance (cell_layout.js). `modules` is
 * that list; a caller may give its own, in the same form.
 */
export const buildCell = (ctx, studsCtx, mode, cell, modules) => whole(cellPieces(ctx, studsCtx, mode, cell, modules));

/**
 * The same in pieces (core/making.js), so that it can be built a little in each frame: a part each, and a part that takes long
 * (`pieces`, beside its `build`) in pieces of its own. `layout` is the cell's, where the caller has it already; `later` leaves out what
 * the page's first picture need not wait for (parts/proteins.js, `drawProteins`).
 */
export function* cellPieces(ctx, studsCtx, mode, cell, modules = CELL_PARTS, layout = makeLayout(mode, cell), later = false) {
  const { style, frame, outline, parts, NUCLEUS, junction, coreAt, coreRadius, uncutSide } = layout;
  const handles = { cages: [], frame, streams: [], signals: [], signalPath: () => new THREE.Vector3() };
  // What a part hands on for those after it and for the builder: the shells' distances, the structures built, the scenery.
  const built = {};
  const env = { ctx, studsCtx, layout, handles, built, later };
  for (const part of modules) {
    Object.assign(built, part.pieces ? yield* part.pieces(env) : part.build(env));
    yield;
  }

  const structures = built.structures || {}, scenery = built.scenery || { items: [], reach: 0, notes: [] };
  handles.probes = {
    // In the nucleus, or in the middle of the free chromosome where a cell has no nucleus.
    nucleus: parts.nucleus ? NUCLEUS.clone().add(new THREE.Vector3(-0.9, style.nucleusRadius * 0.9, 0.9)) : coreAt.clone().add(new THREE.Vector3(-coreRadius * 0.2, coreRadius * 0.85, coreRadius * 0.2)),
    // On the cut faces of the opened nucleus, where a click reaches the chromatin within (cell_structures.js).
    ...(structures.nucleus ? { chromatin: structures.nucleus.probe } : {}),
    cutGel: outline.point(Math.atan2(-7.6, -3.9), -1.7, CUT), // on the cut face of the cytoplasm, well inside the membrane's edge
    uncutSide, // on the side that faces the viewer, below the cut
    sheetCell: new THREE.Vector3(73.4, 6.5, 31.8),
    // On cell growth's arrow and on an ion-driven rotor, where the cell draws them (parts/growth.js, parts/rotor.js).
    ...(built.growthProbe ? { growth: built.growthProbe } : {}),
    ...(built.rotorProbe ? { rotor: built.rotorProbe } : {}),
  };
  handles.shape = shapeOf(outline);
  // Where on the outline the parts stand that something flows through, for flux (layers/cellflux.js).
  handles.spots = { ...SPOT, junction: junction ? SPOT.junction : null, gap: style.neighbourGap };
  // How far outside the cell membrane each shell outside it stands, in the cell's frame (0 where the cell has none).
  handles.shells = built.shells || { outerGap: 0, wallGap: 0 };
  // Drawn to scale: the crowd of proteins drawn in the slab under the cut (parts/cytoplasm.js), for the card's words; and the scale itself.
  handles.crowd = built.crowd || null;
  handles.scale = frame.scale;
  handles.scenery = scenery.items;
  handles.reach = scenery.reach; // how far from the cell's middle its longest thread goes
  // What a loose thing meets as it goes about in a living cell (cell_rooms.js).
  handles.walls = { layout, mitochondria: built.mitochondria ?? null, arcs: structures.arcs ?? [] };
  // What the picture says in words beside the cell (the lens writes them under the stop's name).
  // Short lines, so they stay clear of the names in the columns beside the cell.
  handles.notes = [...(cell.notes || []), ...scenery.notes];
  return handles;
}

/** The outline, for the lens: a point of it, and how far inside it a point is. */
export const shapeOf = (outline) => ({ point: outline.point, depth: (point) => outline.depth(point.x, point.z) });

// ------------------------------------------------------------------ molecules

/**
 * Where the close-up of the membrane is taken, before anything of it is drawn: at the channel on the near side of the cut edge, or
 * at the pump in a cell that has no channel (`pored`); `view`, how wide and how tall a stretch it shows; and whether it is seen from
 * the cell's inside. The lens makes the molecule stop of both sizes from this.
 */
export function closeUpOf(mode, frame, has = () => true) {
  const outline = frame.outline, angle = closeUpAngle(has);
  const at = { outward: outline.normal(angle), centre: outline.point(angle), pored: has("channels") };
  if (mode === "schematic") return { ...at, view: [5.4, 3.6] };
  if (!frame.scale?.fine) return { ...at, view: [0.085 / frame.u, 0.056 / frame.u], fromInside: true }; // 85 nm by 56 nm
  // 85 nm by 56 nm, or as tall as the envelope asks.
  const { nm, envelope, membraneNm } = frame.scale, reach = (envelope?.outer ? envelope.outer.at + envelope.outer.thick / 2 : membraneNm / 2) + 4;
  return { ...at, view: [Math.max(85, reach * 2.6) * nm, Math.max(56, reach * 1.8) * nm], fromInside: true };
}

/**
 * The membrane seen close, at the channel on the near side of the cut edge.
 * Schematic: tails for the lipid beads and ions moving through the pore.
 * Real: the same stretch at true proportions (bilayer about 4.5 nm; the channel and the pump as cell_layout.js's CHANNEL and PUMP).
 */
export function buildMolecules(ctx, mode, frame, has = () => true) {
  const outline = frame.outline;
  const NM = 0.001 / frame.u; // one nanometre, in the cell's frame
  // The close-up is of a channel; in a cell that has none, of a pump.
  const handles = { ...closeUpOf(mode, frame, has), ions: [], ionPath: () => patch.clone() };
  const { outward, pored } = handles, angle = closeUpAngle(has), patch = outline.point(angle), sideways = outline.tangent(angle);
  const membrane = ctx.part("membrane");
  const channel = ctx.part("channels");
  const tails = [];
  if (mode === "schematic") {
    // The lipid heads along the cut edge are counted from the first channel's place, so each tail meets its head.
    const step = beadStep(outline), counted = outline.reach(SPOT.channels[1]);
    const here = counted + Math.round((outline.reach(angle) - counted) / step) * step;
    for (let index = -9; index <= 9; index++) {
      if (Math.abs(index) < 2) continue;
      // One tail for the head on the outer face of the membrane and one for the head on the inner.
      for (const [shift, from, to] of [[0, 0.15, -0.02], [0.2, -0.33, -0.16]]) {
        const a = outline.spot(here + index * step + shift, from, CUT + 0.06), b = outline.spot(here + index * step + shift, to, CUT + 0.06);
        tails.push(a.x, a.y, a.z, b.x, b.y, b.z);
      }
    }
    if (pored) {
      handles.pore = { side: sideways, from: -1.4, to: 1.3, unit: 1, half: 0.05, wide: 0.5, band: [-0.58, 0.38] }; // for ions that go about by chance (cell_living.js): in the channel's own lengths
      handles.ionPath = (t) => patch.clone().addScaledVector(outward, 1.3 - t * 2.7).setY(CUT + 0.12);
      handles.ions = Array.from({ length: 6 }, () => new THREE.Mesh(new THREE.SphereGeometry(0.06, 10, 8), channel.material({ hue: "bioIon", emissive: 0.25, roughness: 0.3 })));
    }
  } else if (frame.scale?.fine) {
    Object.assign(handles, fineCloseUp(ctx, frame, has, { angle, patch, membrane, channel, tails }));
  } else {
    // True proportions: lipid head groups under a nanometre across, in two leaflets 3.8 nm apart.
    const heads = [];
    for (let index = -70; index <= 70; index++) {
      const base = patch.clone().addScaledVector(sideways, index * 0.85 * NM).setY(CUT + 0.5 * NM);
      if (Math.abs(index * 0.85) < CHANNEL.across / 2 + 1.5 || Math.abs(index * 0.85 - 24) < PUMP.across / 2 + 1.8) continue; // the channel and the pump stand here
      for (const leaflet of [1.9, -1.9]) {
        const head = base.clone().addScaledVector(outward, leaflet * NM);
        const end = base.clone().addScaledVector(outward, leaflet * 0.12 * NM);
        heads.push({ position: head });
        tails.push(head.x, head.y, head.z, end.x, end.y, end.z);
      }
    }
    handles.lipids = { heads: instanced(new THREE.SphereGeometry(0.4 * NM, 10, 8), membrane.material({ hue: "bioMembrane", shade: 0.22, roughness: 0.3 }), heads) }; // each with its tail, for a living cell (cell_near.js)
    membrane.add(handles.lipids.heads);
    // A channel: two walls with a pore between (CHANNEL).
    const wall = new THREE.CapsuleGeometry(CHANNEL.wall * NM, (CHANNEL.length - 2 * CHANNEL.wall) * NM, 6, 12).rotateZ(Math.PI / 2);
    channel.add(
      instanced(wall, channel.material({ hue: "bioProtein", roughness: 0.35 }), [-CHANNEL.apart / 2, CHANNEL.apart / 2].map((offset) => ({ position: patch.clone().addScaledVector(sideways, offset * NM).setY(CUT + 0.5 * NM), turn: turnY(-outline.facing(angle)) })))
    );
    // A pump beside it: larger, with most of its bulk on the cytoplasm side.
    const pump = ctx.part("pumps");
    const lobes = pump.material({ hue: "bioPump", roughness: 0.35 });
    for (const [inward, size] of PUMP.lobes) {
      const lobe = new THREE.Mesh(new THREE.SphereGeometry(size * NM, 18, 14), lobes);
      lobe.position.copy(patch).addScaledVector(sideways, 24 * NM).addScaledVector(outward, -inward * NM).setY(CUT + 0.5 * NM);
      pump.add(lobe);
    }
    handles.pore = poreOf(sideways, NM);
    handles.ionPath = (t) => patch.clone().addScaledVector(outward, (11 - t * 22) * NM).setY(CUT + 0.9 * NM);
    handles.ions = Array.from({ length: 7 }, () => new THREE.Mesh(new THREE.SphereGeometry(0.22 * NM, 10, 8), channel.material({ hue: "bioIon", emissive: 0.25, roughness: 0.3 })));
  }
  handles.ions.forEach((ion) => channel.add(ion));
  const strands = new THREE.BufferGeometry();
  strands.setAttribute("position", new THREE.Float32BufferAttribute(tails, 3));
  const lines = new THREE.LineSegments(strands, ctx.neutralLine({ opacity: 0.8, colour: "ghost" }));
  if (handles.lipids) Object.assign(handles.lipids, { tails: strands.attributes.position, lines });
  ctx.illustrate(lines);
  return handles;
}

/** The way through the channel drawn to scale, for ions that go about by chance, in nanometres (`unit`): its ends, half the room there is in the pore and outside it, and from where to where the pore reaches. */
const poreOf = (side, unit) => ({ side, from: -11, to: 11, unit, half: CHANNEL.apart / 2 - CHANNEL.wall - 0.22, wide: 4, band: [-CHANNEL.length / 2, CHANNEL.length / 2] });

/**
 * The close-up drawn to scale in a cell whose molecules are shapes at its stop (a bacterium). As in a
 * large cell, but the membrane follows the cell's own curve (a straight stretch would leave a cell
 * 0.4 µm across by about 9 nm at its ends); a cell with no channels shows its pump in the middle, and
 * no channel; and a cell whose file gives its envelope shows the whole of it: the cell membrane, the
 * wall and the outer membrane at their measured widths (the two outer ones as scenery).
 */
function fineCloseUp(ctx, frame, has, { angle, patch, membrane, channel, tails }) {
  const outline = frame.outline, { nm, envelope, membraneNm } = frame.scale;
  const pored = has("channels"), here = outline.reach(angle), y = CUT + 0.5 * nm;
  const at = (along, out = 0, height = y) => outline.spot(here + along * nm, out * nm, height);
  const leaflet = membraneNm / 2 - 0.35; // head groups a little inside each face of the membrane
  const pumpAlong = pored ? 24 : 0;
  const clear = (x) => (pored && Math.abs(x) < CHANNEL.across / 2 + 1.5) || Math.abs(x - pumpAlong) < PUMP.across / 2 + 1.8;
  const heads = [];
  for (let index = -70; index <= 70; index++) {
    const x = index * 0.85;
    if (clear(x)) continue; // the channel and the pump stand here
    for (const side of [1, -1]) {
      const head = at(x, side * leaflet), end = at(x, side * leaflet * 0.12);
      heads.push({ position: head });
      tails.push(head.x, head.y, head.z, end.x, end.y, end.z);
    }
  }
  membrane.add(instanced(new THREE.SphereGeometry(0.4 * nm, 10, 8), membrane.material({ hue: "bioMembrane", shade: 0.22, roughness: 0.3 }), heads));
  const out = {};
  if (pored) {
    // A channel: two walls with a pore between (CHANNEL).
    const wall = new THREE.CapsuleGeometry(CHANNEL.wall * nm, (CHANNEL.length - 2 * CHANNEL.wall) * nm, 6, 12).rotateZ(Math.PI / 2);
    channel.add(instanced(wall, channel.material({ hue: "bioProtein", roughness: 0.35 }), [-CHANNEL.apart / 2, CHANNEL.apart / 2].map((offset) => ({ position: at(offset), turn: turnY(-outline.facing(angle, offset * nm)) }))));
    out.pore = poreOf(outline.tangent(angle), nm);
    out.ionPath = (t) => at(0, 11 - t * 22, CUT + 0.9 * nm);
    out.ions = Array.from({ length: 7 }, () => new THREE.Mesh(new THREE.SphereGeometry(0.22 * nm, 10, 8), channel.material({ hue: "bioIon", emissive: 0.25, roughness: 0.3 })));
  }
  // A pump: larger, with most of its bulk on the cytoplasm side.
  const pump = ctx.part("pumps");
  const lobes = pump.material({ hue: "bioPump", roughness: 0.35 });
  for (const [inward, size] of PUMP.lobes) {
    const lobe = new THREE.Mesh(new THREE.SphereGeometry(size * nm, 18, 14), lobes);
    lobe.position.copy(at(pumpAlong, -inward));
    pump.add(lobe);
  }
  out.pumpAt = at(pumpAlong);
  // The envelope beyond the cell membrane, where the file gives it: the wall as a band, the outer membrane as two leaflets of heads.
  if (envelope?.wall) {
    const { at: middle, thick } = envelope.wall, inner = [], outer = [];
    for (let x = -72; x <= 72; x += 2) {
      inner.push(at(x, middle - thick / 2));
      outer.push(at(x, middle + thick / 2));
    }
    const strip = new THREE.BufferGeometry().setFromPoints([...inner, ...outer]);
    const index = [];
    for (let k = 0; k + 1 < inner.length; k++) index.push(k, k + 1, inner.length + k, k + 1, inner.length + k + 1, inner.length + k);
    strip.setIndex(index);
    strip.computeVertexNormals();
    ctx.illustrate(new THREE.Mesh(strip, ctx.neutral({ opacity: 0.4, side: THREE.DoubleSide })));
  }
  if (envelope?.outer) {
    const { at: middle, thick } = envelope.outer, side = thick / 2 - 0.35, beads = [];
    for (let index = -70; index <= 70; index++) for (const face of [1, -1]) beads.push({ position: at(index * 0.85, middle + face * side) });
    ctx.illustrate(instanced(new THREE.SphereGeometry(0.4 * nm, 10, 8), ctx.neutral({ opacity: 0.85, glass: 0.2 }), beads));
  }
  out.note = envelope?.outer
    ? `To scale: the inner membrane ${Number(membraneNm.toPrecision(3))} nm thick, the wall ${Number(envelope.wall?.thick.toPrecision(3))} nm and the outer membrane ${Number(envelope.outer.thick.toPrecision(3))} nm, as one paper measured them`
    : `To scale: the membrane about ${Number(membraneNm.toPrecision(2))} nm thick, ${pored ? `the channel ${CHANNEL.across} nm across` : `the pump ${PUMP.across} nm across`}`;
  return out;
}

export { instanced };
