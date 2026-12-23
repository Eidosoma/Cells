// The quality levels: how richly a view that has more than one level is drawn.
//
// Standard is the picture the page has always drawn, and the only one a view without a table of
// levels has. High is drawn over the same scene: what stands where, how large it is and what a
// colour says never change with the level (docs/FLUX_AND_LOOK.md, "Quality levels").
//
// A level is reached only by a word in the address (`quality=high`) for now.
//
// No three.js in here, so that the rules can be tested alone and kept if the renderer changes.

/** The levels, from the lightest up. */
export const LEVELS = ["standard", "high"];

/**
 * What each level asks of the stage, for any view (what a view adds of its own stands in the view's own
 * table, e.g. src/lenses/machines_levels.js).
 *   pixels  the picture's own pixels for each of the page's: at least, at most, and how many in all at most
 *           (a very large window is drawn a little coarser rather than slower);
 *   shadow  the shadow map's side, in texels.
 * None of these has been measured on a screen yet: they are arithmetic (the graphics design, section 3.3).
 */
export const GRADES = {
  standard: { pixels: { least: 0, most: 2, total: Infinity }, shadow: 2048 },
  high: { pixels: { least: 1.5, most: 2.5, total: 12e6 }, shadow: 4096 },
};

/** How many of the picture's pixels stand for one of the page's, on a screen of `ratio`, in a window of `width` by `height`. */
export function pixelsFor(level, ratio, width, height) {
  const { least, most, total } = (GRADES[level] || GRADES.standard).pixels;
  const wanted = Math.min(Math.max(ratio || 1, least), most);
  return Math.min(wanted, Math.max(1, Math.sqrt(total / Math.max(1, width * height))));
}

/**
 * The grounds a level may stand on, a little darker each (page.css, --ground-<name>), for the owner to choose from by the
 * address (`ground=`); "plain" is the page's own ground, as at Standard. The ground is the room's and stands for nothing.
 */
export const GROUNDS = ["plain", "mist", "slate", "dusk"];

export class Quality {
  constructor() {
    this.level = "standard"; // the level reached
    this.listeners = new Set();
  }

  /** Calls back whenever the level reached may have changed. Returns how to stop it. */
  onChange(callback) {
    this.listeners.add(callback);
    return () => this.listeners.delete(callback);
  }

  /** The address's word. Any word that is no level is passed over. */
  ask(word) {
    if (!LEVELS.includes(word) || word === this.level) return false;
    this.level = word;
    for (const callback of this.listeners) callback(this);
    return true;
  }
}
