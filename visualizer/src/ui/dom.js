// A tiny element builder. Text always goes in as text, never as markup.

export function h(tag, props = {}, ...children) {
  const element = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") element.className = value;
    else if (key === "dataset") Object.assign(element.dataset, value);
    else if (key.startsWith("on") && typeof value === "function") element.addEventListener(key.slice(2), value);
    else if (key in element && key !== "list") element[key] = value;
    else element.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    element.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return element;
}

const SVG = "http://www.w3.org/2000/svg";

/** The same for SVG: attributes are set as written, children are elements or text. */
export function svg(tag, attributes = {}, ...children) {
  const element = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes || {})) {
    if (value === null || value === undefined || value === false) continue;
    element.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    element.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return element;
}

export function emit(element, name, detail) {
  element.dispatchEvent(new CustomEvent(name, { detail, bubbles: true, composed: true }));
}

export function formatDate(iso) {
  if (!iso) return "";
  const [year, month, day] = iso.split("-").map(Number);
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  return `${day} ${months[month - 1]} ${year}`;
}

/** The units the page's scale bar writes a length in, each with its power of ten in micrometres, the largest first. */
const BAR_UNITS = [["cm", 4], ["mm", 3], ["µm", 0], ["nm", -3]];

/**
 * The page's scale bar at a zoom: the longest of 1, 2 or 5 times a power of ten micrometres that is no longer than `most`
 * (micrometres), and its words, by one rule at every zoom: in the largest of BAR_UNITS in which its number is at least 1,
 * and below a nanometre in nanometres with its decimals (0.2 nm), so that it never reads nought. Its digits are written
 * from the step and the power, never from a product in floating point: { microns, words }.
 */
export function barLength(most) {
  const power = Math.floor(Math.log10(most)), step = [5, 2, 1].find((value) => value * 10 ** power <= most) ?? 1;
  const [unit, at] = BAR_UNITS.find(([, exponent]) => power >= exponent) ?? BAR_UNITS.at(-1);
  return { microns: Number(`${step}e${power}`), words: `${Number(`${step}e${power - at}`)} ${unit}` };
}

/** A small drawing of how a status looks in the scene: solid, outlined, dashed or crossed. */
export function statusSwatch(status) {
  const swatch = h("span", { class: `swatch swatch-${status || "unstated"}`, "aria-hidden": "true" });
  return swatch;
}
