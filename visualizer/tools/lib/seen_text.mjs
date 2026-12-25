// How large the page's words are seen: every piece of text a page shows, through its shadow roots, each with the size of
// its letters on the screen in CSS pixels, after every scale it is drawn under. The rule it serves (25 December 2026): no
// text of the page is seen under LEAST px (docs/FLUX_AND_LOOK.md, section 14).
//
//   const { under, least, count } = await evaluate(seenText());        // the page as it stands
//   await seenRow({ check, evaluate, where })                           // the row a browser check says of it, and its plant
//   declaredSizes(source)                                               // the sizes a source file writes, for the source's row
//
//   HTML     the computed size times the scale of its own and its ancestors' transforms (and of `zoom`)
//   SVG      the computed size times the scale of getScreenCTM(): a chart's viewBox, and what stands round the drawing
//   a field  an input, a text area or a choice: its own computed size, for its words stand in no text node; a hint in an
//            empty field by its ::placeholder
//   ::before and ::after, where they hold words
//
// A piece is shown when it has a box, is not hidden, is not faded away, and is not kept for a screen reader alone (a box of
// a pixel or less that cuts its content). What is scrolled out of sight is shown: a visitor scrolls. Where a drawing is
// scaled more one way than the other the smaller scale counts. What a canvas draws is not read here: the page draws no word
// on one but in the 3D scene (the Laws library's names on its wall, the signs on a box), which grows as one comes near.

export const LEAST = 12;

/** Run in the page. Self-contained: it is handed over as its own text. */
function read({ least, scope, hidden }) {
  const pieces = [], scales = new Map();
  const up = (node) => node.parentNode instanceof ShadowRoot ? node.parentNode.host : node.parentElement;
  const slanted = (m) => Math.min(Math.hypot(m.a, m.b), Math.hypot(m.c, m.d));
  const scaleOf = (element) => {
    if (!element) return 1;
    if (scales.has(element)) return scales.get(element);
    const style = getComputedStyle(element);
    let own = Number(style.zoom) || 1;
    if (style.transform && style.transform !== "none") own *= slanted(new DOMMatrixReadOnly(style.transform));
    if (style.scale && style.scale !== "none") own *= Math.min(...style.scale.split(" ").slice(0, 2).map(Number));
    const whole = own * scaleOf(up(element));
    scales.set(element, whole);
    return whole;
  };
  const drawnAt = (element) => {
    const matrix = element instanceof SVGGraphicsElement ? element.getScreenCTM() : null;
    return matrix ? slanted(matrix) : scaleOf(element);
  };
  // Why an element is not shown to the eye, or null: "folded" (in a closed disclosure), "faded", "hidden" or "quiet" (for a screen reader alone).
  const kept = (element) => {
    let clear = 1;
    if (!element.checkVisibility()) return "folded";
    if (getComputedStyle(element).visibility !== "visible") return "hidden";
    for (let at = element; at; at = up(at)) {
      const style = getComputedStyle(at);
      clear *= Number(style.opacity);
      if (clear < 0.05) return "faded";
      if (!(at instanceof SVGElement) && at.offsetWidth <= 1 && at.offsetHeight <= 1 && style.overflow !== "visible") return "quiet";
    }
    return null;
  };
  const name = (element) => {
    const one = (at) => at.tagName.toLowerCase() + [...at.classList].map((word) => `.${word}`).join("");
    const chain = [];
    for (let at = element; at && chain.length < 4; at = up(at)) chain.push(one(at));
    return chain.join(" < ");
  };
  const say = (element, words, style, kind) => {
    const why = kept(element);
    if (why && !hidden) return;
    const written = parseFloat(style.fontSize), size = Math.round(written * drawnAt(element) * 100) / 100;
    pieces.push({ text: words.trim().replace(/\s+/g, " ").slice(0, 60), size, written, kind, at: name(element), ...(why ? { why } : {}) });
  };
  const WORDS = /[\p{L}\p{N}\p{P}\p{S}]/u;
  const boxed = (rects) => [...rects].some((box) => box.width > 0 && box.height > 0);
  const walk = (root) => {
    for (const element of root.querySelectorAll("*")) {
      if (/^(script|style|title|desc|noscript|option|template)$/i.test(element.tagName)) continue;
      if (element.shadowRoot) walk(element.shadowRoot);
      if (!element.getClientRects().length) continue;
      const style = getComputedStyle(element);
      if (/^(INPUT|TEXTAREA|SELECT)$/.test(element.tagName)) {
        if (/^(range|checkbox|radio|color|file|hidden)$/.test(element.type)) continue;
        const words = element.tagName === "SELECT" ? [...element.options].map((one) => one.textContent).join(" ") : element.value;
        if (words.trim()) say(element, words, style, "field");
        else if (element.placeholder) say(element, element.placeholder, getComputedStyle(element, "::placeholder"), "field");
        continue;
      }
      for (const node of element.childNodes) {
        if (node.nodeType !== 3 || !WORDS.test(node.data)) continue;
        const range = document.createRange();
        range.selectNodeContents(node);
        if (boxed(range.getClientRects())) say(element, node.data, style, element instanceof SVGElement ? "svg" : "html");
      }
      for (const part of ["::before", "::after"]) {
        const drawn = getComputedStyle(element, part), words = /^"((?:[^"\\]|\\.)*)"/.exec(drawn.content)?.[1];
        if (words && WORDS.test(words) && drawn.display !== "none") say(element, words, drawn, part);
      }
    }
  };
  walk(scope ?? document);
  const seen = pieces.filter((one) => !one.why);
  return { count: seen.length, least: seen.length ? Math.min(...seen.map((one) => one.size)) : null, under: seen.filter((one) => one.size < least), pieces };
}

/**
 * The reading, as an expression for the page (Runtime.evaluate). `scope` is an expression that gives the part of the page
 * read (the whole unless given); `hidden` keeps the pieces that have a box and are not shown, each with why.
 */
export const seenText = ({ least = LEAST - 0.01, scope = "null", hidden = false, pieces = false } = {}) =>
  `((found) => (${pieces ? "found" : "{ count: found.count, least: found.least, under: found.under }"}))((${read})({ least: ${Number(least)}, scope: ${scope}, hidden: ${Boolean(hidden)} }))`;

/**
 * The row a browser check says of the page as it stands: none of its words is seen under LEAST px. Then the fault it is
 * for, planted twice: one of the page's words written a little smaller, and the whole page drawn a little smaller with
 * every size as it is written; each must be caught, and the page read well again after it.
 */
export async function seenRow({ check, evaluate, where = "the page", scope = "null", plant = true }) {
  const read = () => evaluate(seenText({ scope }));
  const seen = await read(), least = Math.floor(seen.least * 100) / 100;
  const smallest = [...new Map(seen.under.map((one) => [one.at, one])).values()].sort((a, b) => a.size - b.size).slice(0, 12);
  console.log(`note  ${where}: ${seen.count} pieces of text, the smallest seen at ${least} px`);
  check(`${where}: every word is seen at ${LEAST} px or more`, seen.count > 0 && !seen.under.length, JSON.stringify([seen.under.length, ...smallest.map((one) => [one.size, one.text, one.at])]));
  if (!plant || seen.under.length) return seen;
  const planted = async (put, back) => {
    await evaluate(put);
    const found = (await read()).under.length;
    await evaluate(back);
    return found;
  };
  const root = scope === "null" ? "document.querySelector('cells-viewer').shadowRoot" : scope;
  const word = `(() => { const walk = (at) => { for (const one of at.querySelectorAll("*")) { if (!(one instanceof SVGElement) && !one.shadowRoot && one.checkVisibility({ visibilityProperty: true, opacityProperty: true }) && one.offsetWidth > 20 && [...one.childNodes].some((node) => node.nodeType === 3 && /\\p{L}{3}/u.test(node.data))) return one; const inside = one.shadowRoot && walk(one.shadowRoot); if (inside) return inside; } return null; }; return walk(${root}); })()`;
  const written = await planted(`(() => { const one = (window.seenPlant = ${word}); one.dataset.was = one.style.fontSize; one.style.setProperty("font-size", "11.5px", "important"); return true; })()`, `(() => { const one = window.seenPlant; one.style.fontSize = one.dataset.was; delete one.dataset.was; delete window.seenPlant; return true; })()`);
  const drawn = await planted(`(() => { document.documentElement.style.transform = "scale(.95)"; return true; })()`, `(() => { document.documentElement.style.transform = ""; return true; })()`);
  const after = (await read()).under.length;
  check(`${where}: a planted fault is caught: a word written at 11.5 px, and the page drawn at 95 % with every size as written`, written > 0 && drawn > 0 && after === 0, JSON.stringify([written, drawn, after]));
  return seen;
}

/**
 * The sizes a source file writes for words, each { line, size, words }: `font-size`, the `font` shorthand, `fontSize`, a
 * scene's `size` of a text and the labels' own `--label…`. `size` is in pixels: of a sum in labels' pixels (--label-px, one
 * pixel or more) its number, of max(), min() and clamp() what they come to at the least; null where it is no size of its own
 * (`inherit`), and "relative" where it hangs on something else (em, %, a number put in as the page runs), which a row lets by
 * by name or not at all.
 */
export function declaredSizes(source) {
  const found = [], LABEL = /^var\(--label(-least)?\)$/;
  const cut = (words) => {
    const parts = [""];
    let deep = 0;
    for (const letter of words) {
      if (letter === "(") deep += 1;
      if (letter === ")") deep -= 1;
      if (letter === "," && !deep) parts.push("");
      else parts[parts.length - 1] += letter;
    }
    return parts.map((part) => part.trim());
  };
  const sizeOf = (words) => {
    const said = words.trim();
    let made;
    if ((made = /^(\d*\.?\d+)px$/.exec(said))) return Number(made[1]);
    if (/^\d+(\.\d+)?$/.test(said)) return Number(said);
    if (LABEL.test(said)) return LEAST; // --label and --label-least are read where they are written
    if ((made = /^calc\((\d*\.?\d+) \* var\(--label-px\)\)$/.exec(said))) return Number(made[1]);
    if ((made = /^(max|min|clamp)\((.*)\)$/s.exec(said))) {
      const parts = cut(made[2]).map(sizeOf);
      if (made[1] === "clamp") return parts[0];
      const known = parts.filter((part) => typeof part === "number");
      if (made[1] === "max" && known.length) return Math.max(...known);
      return known.length === parts.length ? Math.min(...known) : "relative";
    }
    if (/^(inherit|initial|unset)$/.test(said)) return null;
    return "relative";
  };
  const whole = (from) => {
    // One value from `from`: to the end of the declaration, brackets closed.
    let deep = 0, at = from;
    for (; at < source.length; at += 1) {
      const letter = source[at];
      if (letter === "(" || letter === "{") deep += 1;
      else if (!deep && /[;,)}"'`\n]/.test(letter)) break;
      else if (letter === ")" || letter === "}") deep -= 1;
    }
    return source.slice(from, at).trim();
  };
  const put = (at, words) => found.push({ line: source.slice(0, at).split("\n").length, size: sizeOf(words), words });
  for (const made of source.matchAll(/(?<![\w-])(?:font-size["']?\s*:\s*["'`]?|fontSize\s*[:=]\s*["'`]?|--label(?:-least)?\s*:\s*)(?=[^\s"'`])/g)) put(made.index, whole(made.index + made[0].length));
  // The shorthand: the size is what stands before the first slash or family, past the style and the weight.
  for (const made of source.matchAll(/(?<![\w-])font\s*[:=]\s*["'`]?(?=[^\s"'`])/g)) {
    const words = whole(made.index + made[0].length).replace(/^((italic|normal|oblique|bold|bolder|lighter|small-caps|\d{3}|\$\{[^}]*\}(?=\s+\S*px))\s+)+/, "");
    if (/^(inherit|unset|initial)\b/.test(words) || !/^(\d|\.\d|calc|max|min|clamp|var|\$)/.test(words)) continue;
    let deep = 0, end = 0;
    for (; end < words.length && (deep || !/[\s/]/.test(words[end])); end += 1) deep += /[({]/.test(words[end]) ? 1 : /[)}]/.test(words[end]) ? -1 : 0;
    put(made.index, words.slice(0, end));
  }
  // A chart's words are given their size in the scene (src/charts/scene.js): size: 12, or SMALL.
  for (const made of source.matchAll(/(?<![\w-])size: (\d*\.?\d+)(?=\s*[,}])[^\n]*?\bcls: "ch-/g)) put(made.index, made[1]);
  for (const made of source.matchAll(/\bconst SMALL = (\d*\.?\d+)/g)) put(made.index, made[1]);
  return found.sort((a, b) => a.line - b.line);
}
