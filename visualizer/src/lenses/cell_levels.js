// The Cell view above Standard (src/core/quality.js; docs/FLUX_AND_LOOK.md, "Quality levels"): the picture's finer
// pixels and contact shade, which every view with a table gets, and the feeling of being in a liquid (src/core/liquid.js).
//
// Which of the view's materials take the haze, and which never do:
//   take it      the parts and the scenery of the cell in its own colours: solid and glassy parts, dots, thin lines
//                (three.js's standard, point, line and plain materials, as cell_dress.js makes them; the look's own
//                changes to them, core/materials.js, leave three.js's haze as it is);
//   left out     the sheet of cells, the outlines of organ and body, the marks in the page's ink, a machine's closer view;
//   cannot take  the streams of the flux layer (layers/marks/flow.js), which are shaders of our own and have none.
// The rest of the flux layer's marks could take it, so there is no haze at all while any flux shows: their colours say
// how much flows. Nor is there any with "Colour: Status", nor while a saved run plays on the strip.

import * as THREE from "../three.js";
import { Liquid, WATER, liquidOf, shareAt } from "../core/liquid.js";

/**
 * What the view has at each level above Standard, over its look (LOOK, cell.js):
 *   liquid   on     whether the view wears it unless the address says otherwise (`liquid=`);
 *            most   how far toward the tint the cell's far side goes, seen from anywhere: 0 is not at all, 1 is all the way
 *                   (`dark` has its own, and begins a little later: a fifth of the way to a dark tint is hardly seen on a dark ground);
 *            threads  and the end of its longest thread, which may stand many times farther off;
 *            from   where the haze begins, as a share of the way from the camera to what it looks at and past it;
 *            back   what is left of the light from behind and below, which a liquid takes some of;
 *            and the liquid's colours, the same for every view (WATER).
 */
const LIQUID = { on: true, most: 0.2, dark: { most: 0.36, from: 0.9 }, threads: 0.45, from: 0.85, back: 0.8, ...WATER };
export const CELL_LEVELS = { high: { liquid: LIQUID }, film: { liquid: LIQUID } };

/** The zones of the cell itself (cell.js, build): the haze is theirs alone. */
const HAZED = ["cell", "studs", "molecules"];

/** The liquid over the Cell view: put on with a level, kept on what is built anew, taken off whole. Nothing of it runs at Standard. */
export class CellLiquid {
  constructor(lens) {
    this.lens = lens;
    this.liquid = new Liquid(lens.stage, () => this.where());
    this.forward = new THREE.Vector3();
  }

  /** The liquid of the level the view is drawn at, or null. */
  get row() {
    const { stage } = this.lens;
    return liquidOf(CELL_LEVELS[stage.level], stage.liquidAsked);
  }

  get worn() {
    return Boolean(this.liquid.row);
  }

  /** Put on, or taken off, as the level now has it; and put on what was built since. */
  dress() {
    const { stage, root, zones } = this.lens, { row } = this;
    const takes = new Set();
    if (row) {
      for (const zone of zones) {
        if (!HAZED.includes(zone.name)) continue;
        for (const part of zone.parts) for (const material of part.materials) takes.add(material);
        for (const material of zone.neutrals) if (!material.isSpriteMaterial) takes.add(material);
      }
    }
    const had = this.worn;
    this.liquid.wear(row, root, takes);
    if (row || had) stage.setGround?.(row?.ground ?? null);
  }

  off() {
    if (!this.worn) return;
    this.liquid.off();
    this.lens.stage.setGround?.(null);
  }

  /** The haze's colour, by the theme. */
  tint() {
    this.liquid.tint();
  }

  /** What is left of the light from behind (`light`, cell.js). */
  get back() {
    return this.row?.back ?? 1;
  }

  /** Where the haze lies for the camera as it stands, and how strong: none while a colour in the picture says anything but the kind of part. */
  where() {
    const { lens } = this, { rig, camera } = lens.stage;
    const zone = lens.zones.find((item) => item.name === "cell" && lens.shows(item));
    const quiet = lens.colourBy !== "biology" || lens.flux.flowing || lens.machine?.open || lens.stagePlayer?.playing;
    const strength = quiet || !zone ? 0 : Math.max(0, Math.min(1, zone.fade));
    if (!strength) return { strength: 0 };
    // The cell stands round the scene's middle: the depth of its middle, and of its far side.
    const { frame, reach = 0 } = lens.cells[lens.sizeMode];
    const body = Math.hypot(frame.long / 2, frame.top) * lens.u, threads = Math.max(body, reach * lens.u);
    const middle = -camera.position.dot(camera.getWorldDirection(this.forward));
    const { most, threads: least, from: begins } = this.liquid.now, from = begins * rig.distance, far = middle + body;
    if (!(far > from)) return { strength: 0 };
    // A thread that goes on far behind the cell would be lost in a haze that is `most` at the cell's far side: the haze is thinned until it is not.
    return { from, to: Math.max(far, from + ((middle + threads - from) * shareAt(most)) / shareAt(least)), strength };
  }
}
