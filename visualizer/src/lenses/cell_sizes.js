// The cell in its two Sizes (cell.js, SIZE_MODES), of which a view shows one at a time. The size shown is drawn at once; the other is as
// good as there, and is drawn a little in each frame once the picture stands, or as soon as something of it is asked for.
//
// What both need from the start is known before anything is drawn: where every part stands (cell_layout.js), the outline, the scale and
// the place of the membrane's close-up. The stops, the ranges and the camera's limits of both sizes are made from that.

import { buildMolecules, cellPieces, closeUpOf, shapeOf } from "./cell_parts.js";
import { makeLayout } from "./cell_layout.js";

/** What a cell hands on only once it is drawn (cell_parts.js, `cellPieces`), and its close-up. */
const DRAWN = ["cages", "streams", "signals", "signalPath", "structures", "probes", "spots", "shells", "crowd", "scenery", "reach", "walls", "notes", "molecule"];

/**
 * One size of the cell. `handles` is what the view and the page's checks read of it (`cells[mode]`, cell.js): asked for what is not
 * drawn yet, it has `lens` draw the rest at once (`finishSize`). `cell` is what the species says of it, as `buildCell` asks for it.
 */
export class CellSize {
  constructor(lens, mode, cell) {
    const layout = makeLayout(mode, cell), { frame } = layout, handles = { frame, scale: frame.scale, shape: shapeOf(frame.outline), closeUp: closeUpOf(mode, frame, cell.has) };
    for (const key of DRAWN) Object.defineProperty(handles, key, { configurable: true, enumerable: true, get: () => (lens.finishSize(), handles[key]) });
    Object.assign(this, { lens, mode, cell, layout, handles, zones: ["cell", "studs", "molecules"].map((name) => lens.zone(name, mode, lens.u)) });
  }

  /** `key` as another size has it, until this one is drawn: near enough for a moment, and asking it draws nothing. */
  borrow(key, { [key]: value }) {
    Object.defineProperty(this.handles, key, { configurable: true, enumerable: true, value });
    this.borrowed = true;
  }

  /** All of it drawn, in pieces (core/making.js); `later`: all but what the page's first picture need not wait for (`handles.crowd.coming`, parts/proteins.js). */
  *drawing(later = false) {
    const { lens, mode, cell, layout, handles, zones } = this, [inside, studs, molecules] = zones.map((zone) => lens.context(zone));
    const drawn = yield* cellPieces(inside, studs, mode, cell, undefined, layout, later);
    drawn.molecule = buildMolecules(molecules, mode, layout.frame, cell.has);
    for (const zone of zones) for (const part of zone.parts) part.anchor?.multiplyScalar(lens.u);
    for (const [key, value] of Object.entries(drawn)) Object.defineProperty(handles, key, { configurable: true, enumerable: true, writable: true, value });
  }
}
