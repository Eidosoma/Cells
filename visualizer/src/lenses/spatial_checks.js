// Each run's whole check, paced on the page (FIELDS.md, "Built" of the scale round; the contract's text, "When a field's
// rows are held"; the reader's `run.verify`, `run.check.state` and `run.fieldRowsHeld`). The seam the lens calls
// (spatial.js): `start` once the arms are built and drawn, `stop` where the arms change or the visitor leaves, `held` for
// whether a field's row may be drawn, `pending` while it waits, `dispose`. Filled in this round.

export class RunChecks {
  /** `view` is the lens. */
  constructor(view) {
    this.view = view;
  }

  /** Start each shown run's check, once its first picture is drawn. */
  start() {}

  /** Stop every check under way (the arms change, or the visitor leaves the view). */
  stop() {}

  /** Whether a field's saved row at a time may be drawn, probed, charted or marked: only once its run's check holds it. */
  held(run, fieldId, time, side = "at") {
    return true;
  }

  /** Whether a check is under way that the lens waits for. */
  get pending() {
    return false;
  }

  dispose() {
    this.stop();
  }
}
