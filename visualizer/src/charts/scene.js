// What a chart is drawn as, with no page under it: a scene of plain marks in pixels, and three ways out of it.
//
//   scene       { width, height, items }, each item a rect, a line, a path of polylines, dots, a text, or a view (a
//               window of its own that cuts what is drawn in it to its box)
//   treeOf      the scene as a tree of SVG elements, each { tag, attrs, children }: the one description both the file
//               and the page are made from, so that the page draws what the file holds
//   writeSvg    that tree as text: an SVG file
//   paint       the scene drawn on a canvas's 2D context given to it (a PNG)
//
// Colours are written out (THEMES), never left to a stylesheet: a chart in a file has no page to take them from. The
// two themes are the page's own tokens (src/page.css) and the spatial replay's own tones (src/lenses/spatial_card.js,
// spatial_colour.js); tests/spatial_charts.test.mjs holds them equal. No text is measured: there is no page to measure
// it on, so a width is estimated from the number of characters, on the wide side, and a long line is wrapped by it.

/** The fonts a chart's words are written in: the page's own body font first, then what a machine has. */
export const FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif";

/**
 * The two themes. `surface` is the card a chart stands on; `ink`, `muted` and `line` the page's text, quiet text and
 * hairlines; `arms` the two runs shown side by side, as the card tells them apart; `tones` the tones of a category or
 * of series overlaid in one run, told apart for every kind of sight; `other` a state past the tones; `mixed` a pixel
 * column that holds more than one state.
 */
export const THEMES = Object.freeze({
  light: Object.freeze({ id: "light", surface: "#ffffff", ink: "#12283a", muted: "#566878", line: "#d6dee6", arms: ["#1f6fd0", "#c5771f"], tones: ["#0072b2", "#e69f00", "#c3003c", "#8424e8", "#00c49a"], other: "#9aa8b6", mixed: "#566878" }),
  dark: Object.freeze({ id: "dark", surface: "#162432", ink: "#e6edf3", muted: "#95a6b7", line: "#283b4d", arms: ["#5b9dee", "#c5771f"], tones: ["#56b4e9", "#e69f00", "#963cff", "#e10f5a", "#c3e196"], other: "#6c7e90", mixed: "#95a6b7" }),
});

/** The dashes that tell series apart where colour already tells the runs apart: unbroken, long, short. */
export const DASHES = Object.freeze([null, "7 4", "2 3"]);

/** The size of a chart's words, in pixels: none is smaller. What says less is told by the muted ink, never by its size. */
export const SMALL = 12;
/** From one line of a chart's small words to the next. */
export const LINE = 15;

/** How wide a text is, about, in pixels: estimated on the wide side, since nothing here can measure it. */
export const widthOf = (text, size) => String(text).length * size * 0.62;

/** A text cut into lines no wider than `width` (estimated), at its spaces; a word longer than a line is left whole. */
export function wrap(text, width, size) {
  const most = Math.max(8, Math.floor(width / (size * 0.62))), lines = [];
  let line = "";
  for (const word of String(text).split(/\s+/).filter(Boolean)) {
    if (line && line.length + 1 + word.length > most) {
      lines.push(line);
      line = word;
    } else line = line ? `${line} ${word}` : word;
  }
  if (line) lines.push(line);
  return lines;
}

/** A text no wider than `width` (estimated): cut with an ellipsis where it is longer. */
export function fit(text, width, size) {
  const most = Math.max(2, Math.floor(width / (size * 0.62))), words = String(text);
  return words.length > most ? `${words.slice(0, most - 1).trimEnd()}…` : words;
}

/** Whether a fill is light enough that words on it are written dark. */
export function lightFill(hex) {
  const value = /^#([0-9a-f]{6})$/i.exec(hex)?.[1];
  if (!value) return true;
  const [r, g, b] = [0, 2, 4].map((at) => parseInt(value.slice(at, at + 2), 16) / 255).map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.3;
}

// ------------------------------------------------------------ the marks

export const rect = (x, y, w, h, fill, more = {}) => ({ kind: "rect", x, y, w, h, fill, ...more });
export const line = (x1, y1, x2, y2, stroke, more = {}) => ({ kind: "line", x1, y1, x2, y2, stroke, width: 1, ...more });
/** Polylines: `lines` is a list of flat lists of x, y. */
export const path = (lines, stroke, more = {}) => ({ kind: "path", lines, stroke, width: 2, ...more });
/** Dots: `points` is a flat list of x, y. */
export const dots = (points, fill, more = {}) => ({ kind: "dots", points, fill, r: 1.5, ...more });
export const text = (x, y, words, fill, more = {}) => ({ kind: "text", x, y, text: String(words), fill, size: SMALL, ...more });
/** A window of its own at (x, y): what is drawn in it is in its own coordinates and is cut to its box. */
export const view = (x, y, w, h, items, more = {}) => ({ kind: "view", x, y, w, h, items, ...more });
/** Items moved together. */
export const group = (x, y, items, more = {}) => ({ kind: "group", x, y, items, ...more });

// ------------------------------------------------------------ the tree of SVG elements

/** A number as a file writes it: two decimals at most, and no trailing nought. */
export const fix = (value) => String(Math.round(value * 100) / 100);

function dOf(lines) {
  const out = [];
  for (const points of lines) {
    for (let k = 0; k + 1 < points.length; k += 2) out.push(`${k ? "L" : "M"}${fix(points[k])} ${fix(points[k + 1])}`);
  }
  return out.join("");
}

function dotsOf(points) {
  const out = [];
  for (let k = 0; k + 1 < points.length; k += 2) out.push(`M${fix(points[k])} ${fix(points[k + 1])}h0`);
  return out.join("");
}

const withClass = (attrs, item) => (item.cls ? { class: item.cls, ...attrs } : attrs);

/** One mark as an SVG element: { tag, attrs, children }. */
export function elementOf(item) {
  if (item.kind === "rect") return { tag: "rect", attrs: withClass({ x: fix(item.x), y: fix(item.y), width: fix(Math.max(0, item.w)), height: fix(Math.max(0, item.h)), fill: item.fill, ...(item.rx ? { rx: fix(item.rx) } : {}), ...(item.opacity !== undefined ? { opacity: fix(item.opacity) } : {}), ...(item.stroke ? { stroke: item.stroke, "stroke-width": fix(item.strokeWidth ?? 1) } : {}) }, item), children: [] };
  if (item.kind === "line") return { tag: "line", attrs: withClass({ x1: fix(item.x1), y1: fix(item.y1), x2: fix(item.x2), y2: fix(item.y2), stroke: item.stroke, "stroke-width": fix(item.width), ...(item.opacity !== undefined ? { opacity: fix(item.opacity) } : {}) }, item), children: [] };
  if (item.kind === "path") return { tag: "path", attrs: withClass({ d: dOf(item.lines), fill: "none", stroke: item.stroke, "stroke-width": fix(item.width), "stroke-linejoin": "round", "stroke-linecap": "round", ...(item.dash ? { "stroke-dasharray": item.dash } : {}) }, item), children: [] };
  if (item.kind === "dots") return { tag: "path", attrs: withClass({ d: dotsOf(item.points), fill: "none", stroke: item.fill, "stroke-width": fix(item.r * 2), "stroke-linecap": "round" }, item), children: [] };
  if (item.kind === "text") return { tag: "text", attrs: withClass({ x: fix(item.x), y: fix(item.y), "font-size": fix(item.size), ...(item.weight ? { "font-weight": String(item.weight) } : {}), fill: item.fill, ...(item.anchor && item.anchor !== "start" ? { "text-anchor": item.anchor } : {}) }, item), children: [item.text] };
  if (item.kind === "view") return { tag: "svg", attrs: withClass({ x: fix(item.x), y: fix(item.y), width: fix(item.w), height: fix(item.h), overflow: "hidden" }, item), children: item.items.map(elementOf) };
  if (item.kind === "group") return { tag: "g", attrs: withClass(item.x || item.y ? { transform: `translate(${fix(item.x)} ${fix(item.y)})` } : {}, item), children: item.items.map(elementOf) };
  throw new Error(`a scene has no mark of the kind ${JSON.stringify(item.kind)}`);
}

/**
 * A scene as a tree of SVG elements: { tag, attrs, children }, a child an element or a text. `title` and `says` are
 * what the picture is, in words, for a reader who does not see it.
 */
export function treeOf(scene, { title = null, says = null } = {}) {
  const head = [title ? { tag: "title", attrs: {}, children: [title] } : null, says ? { tag: "desc", attrs: {}, children: [says] } : null].filter(Boolean);
  return { tag: "svg", attrs: { xmlns: "http://www.w3.org/2000/svg", width: fix(scene.width), height: fix(scene.height), viewBox: `0 0 ${fix(scene.width)} ${fix(scene.height)}`, "font-family": FONT, role: "img" }, children: [...head, ...scene.items.map(elementOf)] };
}

const escape = (value, quoted) => String(value).replace(/[&<>"]/g, (c) => (c === "&" ? "&amp;" : c === "<" ? "&lt;" : c === ">" ? "&gt;" : quoted ? "&quot;" : c)).replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f]/g, "");

/** A tree of elements as the text of an SVG file. Every word and every value is escaped: a package's words are data. */
export function writeSvg(tree) {
  const out = [];
  const write = (node, depth) => {
    const pad = " ".repeat(depth), attrs = Object.entries(node.attrs).map(([key, value]) => ` ${key}="${escape(value, true)}"`).join("");
    if (!node.children.length) return out.push(`${pad}<${node.tag}${attrs}/>`);
    if (node.children.every((child) => typeof child === "string")) return out.push(`${pad}<${node.tag}${attrs}>${node.children.map((child) => escape(child, false)).join("")}</${node.tag}>`);
    out.push(`${pad}<${node.tag}${attrs}>`);
    for (const child of node.children) write(child, depth + 1);
    out.push(`${pad}</${node.tag}>`);
  };
  write(tree, 0);
  return `${out.join("\n")}\n`;
}

/** A scene as the text of an SVG file. */
export const svgOf = (scene, words = {}) => writeSvg(treeOf(scene, words));

// ------------------------------------------------------------ a canvas

/** Draw a scene on a canvas's 2D context, as the SVG draws it. `scale` is the pixels of the canvas for each of the scene's. */
export function paint(scene, context, { scale = 1 } = {}) {
  const draw = (items) => {
    for (const item of items) {
      context.save();
      context.globalAlpha *= item.opacity ?? 1;
      if (item.kind === "rect") {
        context.fillStyle = item.fill;
        if (item.rx && context.roundRect) {
          context.beginPath();
          context.roundRect(item.x, item.y, item.w, item.h, item.rx);
          context.fill();
        } else context.fillRect(item.x, item.y, item.w, item.h);
        if (item.stroke) {
          context.strokeStyle = item.stroke;
          context.lineWidth = item.strokeWidth ?? 1;
          context.strokeRect(item.x, item.y, item.w, item.h);
        }
      } else if (item.kind === "line") {
        context.strokeStyle = item.stroke;
        context.lineWidth = item.width;
        context.beginPath();
        context.moveTo(item.x1, item.y1);
        context.lineTo(item.x2, item.y2);
        context.stroke();
      } else if (item.kind === "path") {
        context.strokeStyle = item.stroke;
        context.lineWidth = item.width;
        context.lineJoin = "round";
        context.lineCap = "round";
        context.setLineDash(item.dash ? item.dash.split(" ").map(Number) : []);
        context.beginPath();
        for (const points of item.lines) for (let k = 0; k + 1 < points.length; k += 2) context[k ? "lineTo" : "moveTo"](points[k], points[k + 1]);
        context.stroke();
      } else if (item.kind === "dots") {
        context.fillStyle = item.fill;
        context.beginPath();
        for (let k = 0; k + 1 < item.points.length; k += 2) {
          context.moveTo(item.points[k] + item.r, item.points[k + 1]);
          context.arc(item.points[k], item.points[k + 1], item.r, 0, 2 * Math.PI);
        }
        context.fill();
      } else if (item.kind === "text") {
        context.fillStyle = item.fill;
        context.font = `${item.weight ?? 400} ${item.size}px ${FONT}`;
        context.textAlign = item.anchor === "middle" ? "center" : item.anchor === "end" ? "right" : "left";
        context.textBaseline = "alphabetic";
        context.fillText(item.text, item.x, item.y);
      } else if (item.kind === "view") {
        context.translate(item.x, item.y);
        context.beginPath();
        context.rect(0, 0, item.w, item.h);
        context.clip();
        draw(item.items);
      } else if (item.kind === "group") {
        context.translate(item.x, item.y);
        draw(item.items);
      }
      context.restore();
    }
  };
  context.save();
  context.scale(scale, scale);
  draw(scene.items);
  context.restore();
}
