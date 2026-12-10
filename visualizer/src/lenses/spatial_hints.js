// A package's hints, read (PRESENTATION.md; the reader's `pkg.hint()`): how the package asks to be opened, applied once
// and marked, the visitor's address winning word by word. The seam the lens calls (spatial.js): `read` once the package
// is open and before any arm is shown, `arms` for the runs or the comparison the hint asks for (null: the viewer's own
// opening), `settle` once the arms are built, `pending` while it waits, `dispose`. Filled in this round.

export class HintChoice {
  /** `view` is the lens. */
  constructor(view) {
    this.view = view;
  }

  /** Read the package's hint, once, after the manifest and before any arm is shown. */
  async read() {}

  /** The arms the hint asks to open on, where it asks for them and the address does not: null for the viewer's own opening. */
  arms() {
    return null;
  }

  /** Once the arms are built: apply what the hint asks for them, once. */
  settle() {}

  /** Whether something the hint asked for is still on its way: the lens is not at rest until it is. */
  get pending() {
    return false;
  }

  dispose() {}
}
