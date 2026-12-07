// The shells of a cell's envelope: the cell membrane's glass shell, and the wall and the second membrane that stand
// outside it, each at one distance from the cell membrane all round. Moved here from the membrane's part module
// (parts/membrane.js), which draws them cut open, so that a cell drawn whole (a body model of a replay,
// src/bodies/) has the same shells from the same lines.
//
// Each shell stands at one distance outside the cell membrane all round, as an envelope does: the cell's own surface
// set out by that distance. The schematic distances are a share of the cell's half-width, the picture's choice. To
// scale, a cell whose file gives its envelope's widths has each shell at its measured place, to the shell's middle
// (cell_layout.js, envelopeOf). A cell with two membranes and a wall has its wall between them, so the second
// membrane is the outermost shell.
//
// Nothing here draws a cut: `clip` only says whether a shell's material is cut open at the zone's cut.

import * as THREE from "../../three.js";
import { solidGeometry } from "../shapes.js";
import { middle } from "../cell_scenery.js";

/** Whether a shell stands at the place its species' file measures: its envelope gives it, and the cell's molecules are drawn as shapes. */
export const measuredShell = (layout, shell) => Boolean(layout.envelope?.[shell] && layout.fine);

/**
 * How far outside the cell membrane each shell outside it stands, in the cell's frame: { wallGap, outerGap }, 0 for a
 * shell the cell has not.
 */
export function shellGaps(layout) {
  const { real, parts, frame, nm, envelope } = layout;
  const two = parts.membranes === 2;
  const side = frame.equator.apothem; // the cell's half-width at its widest girth
  const measured = (shell) => measuredShell(layout, shell);
  const wallGap = !parts.wall ? 0 : measured("wall") ? envelope.wall.at * nm : parts.wall_nm !== undefined && real ? middle(parts.wall_nm) / 1000 / frame.u : side * (two ? 0.035 : 0.045);
  const outerGap = !two ? 0 : measured("outer") ? envelope.outer.at * nm : parts.wall ? Math.max(side * 0.075, wallGap + side * 0.04) : side * 0.035;
  return { wallGap, outerGap };
}

/** The shells outside the cell membrane, the inner first: [{ name: "wall" | "outer", gap }]. */
export function shellsOf(layout, gaps = shellGaps(layout)) {
  const { parts } = layout;
  return [...(parts.wall ? [{ name: "wall", gap: gaps.wallGap }] : []), ...(parts.membranes === 2 ? [{ name: "outer", gap: gaps.outerGap }] : [])];
}

/** The closed surface that stands `gap` outside the cell membrane all round. */
export function shellSolid(layout, gap) {
  const { frame, TOP, BASE, BEVEL } = layout;
  return solidGeometry(frame.equator.inset(-gap), TOP + gap, BASE - gap, BEVEL + gap);
}

/** The cell membrane's glass shell, in the membrane part's own material: drawn after what is inside it, so that it tints them like glass. */
export function membraneShell(layout, membrane, { clip = true } = {}) {
  const { prism, style } = layout;
  const shell = new THREE.Mesh(prism, membrane.material({ hue: "bioMembrane", opacity: style.shellOpacity, side: THREE.DoubleSide, clip, roughness: 0.25, depthWrite: false, rim: 0.5, alphaRim: 0.5, shimmer: true }));
  shell.renderOrder = 6;
  return shell;
}

/** A shell outside the cell membrane, as clear glass scenery. */
export function outerShell(layout, ctx, gap, { clip = true } = {}) {
  const outer = new THREE.Mesh(shellSolid(layout, gap), ctx.neutral({ opacity: 0.1, glass: 0.35, clip, side: THREE.DoubleSide }));
  outer.renderOrder = 7;
  return outer;
}
