// A picture that goes on standing while the next one is made (cell.js, `draw`): what shows is another species already, and nothing of it is
// drawn before all of it is there. The canvas keeps its last picture for as long as nothing is drawn into it, and the names over it stay
// where they are, so the visitor sees one whole picture and then the other. In between the page answers: the next picture is made a few
// milliseconds at a time, and any press, key or turn of the wheel ends the hold first and so meets the new one.

import { PIECES_MS } from "../core/making.js";
import { waits } from "../core/waits.js";

const TOUCHES = ["pointerdown", "wheel", "keydown"];
/** How long a picture is held, in milliseconds, before the page's bar is told of a wait (core/waits.js): most are over sooner, and the bar has nothing to say of them. */
const LONG = 750;
/** The page's bar told of a wait (begun `ahead`) once that is a long one. */
export const patience = (wait) => performance.now() - wait.since > LONG && wait.wanted();

export class Hold {
  /** `pieces` (core/making.js) make what the next picture needs; `over` puts it there, and ends the hold first (`end`): once all is made, or before that where somebody cannot wait. */
  constructor(stage, pieces, over) {
    const { width, height } = stage.renderer.domElement;
    Object.assign(this, { stage, over, width, height, wait: waits.begin("the picture", { ahead: true }) });
    // Somebody draws all the same (a check's own picture, a change of level): the new one is put there first, and then what every picture has done before it is done for this one too.
    this.guard = () => {
      over();
      for (const callback of [...stage.beforeDraw]) stage.beforeDraw.delete(callback), stage.beforeDraw.add(callback);
    };
    stage.beforeDraw.add(this.guard);
    for (const name of TOUCHES) globalThis.addEventListener?.(name, over, { capture: true, passive: true });
    const step = () => {
      patience(this.wait);
      for (const until = performance.now() + PIECES_MS; performance.now() < until; ) if (pieces.next().done) return over();
      this.timer = setTimeout(step);
    };
    this.timer = setTimeout(step);
  }

  /** At a frame: whether the old picture may stand on, and then none is drawn. It may not where the canvas has another size, and so is empty. */
  stands() {
    const { stage, width, height } = this, { domElement } = stage.renderer;
    if (domElement.width !== width || domElement.height !== height) return false;
    stage.needsRender = false;
    return true;
  }

  end() {
    clearTimeout(this.timer);
    this.stage.beforeDraw.delete(this.guard);
    for (const name of TOUCHES) globalThis.removeEventListener?.(name, this.over, { capture: true });
    this.wait.end();
  }
}
