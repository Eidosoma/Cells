// Saving a chart of the spatial replay's workbench (spatial_workbench.js) from the page: as SVG, as PNG, and its
// plotted samples as CSV.
//
// A file is handed to the browser as a download. The page's content policy (tools/lib/build_page.mjs:
// contentSecurityPolicy, which the local server serves and which is close to the published frame's) does not forbid
// that: it rules what the page loads, and a download made of the page's own bytes loads nothing. What can forbid it is
// the frame the page is shown in: a page inside another page's sandboxed frame is refused a download unless that frame
// allows it, and the browser tells the page nothing. The page cannot read its frame's rules. So:
//
//   - a page that is its own window saves, and says what it saved;
//   - a page shown inside another page tries, and says that it cannot know whether the file came: it puts the file's
//     own text beside the words to be copied (a picture is shown to be saved by hand), so that nothing is lost in
//     silence;
//   - where the browser has no way to make the file at all, it says so.
//
// `inFrame` is that one predicate. It is read once from the window, and the browser check sets it by hand to see the
// words that a frame gets (tools/check_spatial.mjs).

import { paint } from "../charts/scene.js";

/** Text longer than this is not put on the page to be copied: its length is said. */
export const COPY_LIMIT = 2 << 20;

/** Whether a window is shown inside another page. A window that may not look at its top is inside another. */
export function insideFrame(win = globalThis) {
  try {
    return Boolean(win?.self) && win.self !== win.top;
  } catch {
    return true;
  }
}

export class Saver {
  constructor({ document = globalThis.document, win = globalThis } = {}) {
    this.document = document;
    this.win = win;
    this.inFrame = insideFrame(win);
    /** The last file made: { name, type, text, bytes }, `text` null for a picture. For the checks. */
    this.last = null;
  }

  /**
   * Hand a file to the browser. `parts` is its text in pieces, or one Blob. Returns { saved, name, says, copy }:
   * `says` is what the page tells the visitor, and `copy` the text to put beside it, or null.
   */
  give(name, type, parts) {
    const document = this.document, URLs = this.win?.URL;
    const text = parts instanceof Blob ? null : parts.join("");
    this.last = { name, type, text, bytes: parts instanceof Blob ? parts.size : null };
    if (!document || typeof Blob === "undefined" || typeof URLs?.createObjectURL !== "function") return { saved: false, name, says: `${name} cannot be saved here: this browser gives a page no way to make a file.`, copy: text };
    const blob = parts instanceof Blob ? parts : new Blob(parts, { type });
    this.last.bytes = blob.size;
    const address = URLs.createObjectURL(blob), link = document.createElement("a");
    link.href = address;
    link.download = name;
    link.rel = "noopener";
    link.style.display = "none";
    document.body.append(link);
    link.click();
    link.remove();
    this.win.setTimeout(() => URLs.revokeObjectURL(address), 60000);
    if (!this.inFrame) return { saved: true, name, says: `Saved ${name} (${blob.size.toLocaleString("en-US")} bytes).`, copy: null };
    const long = text !== null && text.length > COPY_LIMIT;
    return {
      saved: false,
      name,
      says: `${name} was handed to the browser, but this page is shown inside another page, whose frame may refuse a download without saying so. ${text === null ? "If no file came, the picture is below: save it from there by hand." : long ? `If no file came: its text is too long to show here (${text.length.toLocaleString("en-US")} characters). Open this page in a window of its own to save it.` : "If no file came, its text is below to copy."}`,
      copy: long ? null : text,
    };
  }

  /** A scene as a PNG, drawn on a canvas at `scale` pixels for each of the scene's: resolves to a Blob, or null where the browser makes none. */
  picture(scene, scale = 2) {
    const canvas = this.document?.createElement?.("canvas"), context = canvas?.getContext?.("2d");
    if (!context) return Promise.resolve(null);
    canvas.width = Math.ceil(scene.width * scale);
    canvas.height = Math.ceil(scene.height * scale);
    paint(scene, context, { scale });
    return new Promise((resolve) => canvas.toBlob((blob) => resolve(blob), "image/png"));
  }
}
