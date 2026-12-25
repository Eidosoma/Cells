// The picture as it stood, laid over the one drawn in its place, so that a better picture fades in instead of jumping
// (src/core/stage.js, changeOver). It is a copy made by the browser, with the ground behind it: no shader, no second scene.

/**
 * A copy of what `canvas` shows, over it, its ground included; null where the browser gives no surface to copy to. It must
 * be made in the same task as the picture's draw: after it, the browser may have let the drawing go.
 */
export function coverOf(canvas, view = globalThis) {
  const copy = canvas.ownerDocument.createElement("canvas");
  copy.width = canvas.width;
  copy.height = canvas.height;
  const pen = copy.getContext("2d");
  if (!pen || !canvas.parentNode) return null;
  const { backgroundImage, backgroundColor } = view.getComputedStyle(canvas.parentNode);
  pen.drawImage(canvas, 0, 0);
  copy.setAttribute("aria-hidden", "true");
  Object.assign(copy.style, { position: "absolute", inset: "0", width: "100%", height: "100%", pointerEvents: "none", backgroundImage, backgroundColor });
  canvas.after(copy);
  let gone = false;
  const drop = () => {
    if (gone) return;
    gone = true;
    copy.remove();
    copy.width = copy.height = 0; // its memory let go now, not when the browser next tidies
  };
  return {
    drop,
    /** Fades away over so many milliseconds, then calls back. */
    fade(milliseconds, done) {
      copy.style.transition = `opacity ${milliseconds}ms ease-out`;
      copy.getBoundingClientRect(); // the browser takes the copy as it stands before it is told to fade
      copy.style.opacity = "0";
      view.setTimeout(() => {
        drop();
        done?.();
      }, milliseconds + 50);
    },
  };
}
