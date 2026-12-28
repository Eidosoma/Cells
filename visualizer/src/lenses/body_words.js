// Where the words beside an organ or a body stand: off the drawing, clear of the page's cards and of each other, and near what they say it of. Worked out once for a stop as
// its camera sees it, in the page's pixels; in the world the words then hold their place, as everything drawn does. The work is given as pieces (core/making.js),
// a millisecond or so each, so that it can be done while the camera is on its way there.

const GRID = 12, STEP = 24, EDGE = 10;

/**
 * What the camera of a stop sees: a place in the world to the page's pixels, and back to the plane across the view that holds the world's middle (there lies the sheet).
 * `insets`: what the page's panels take of the picture, in whose room its middle then stands (Stage.setInsets).
 */
export function viewOf({ target, distance, azimuth: a, polar: p }, fov, width, height, { right: taken = 0, bottom = 0, left = 0 } = {}) {
  const midX = (width + left - taken) / 2, midY = (height - bottom) / 2;
  const right = [Math.cos(a), 0, -Math.sin(a)], up = [-Math.cos(p) * Math.sin(a), Math.sin(p), -Math.cos(p) * Math.cos(a)], toward = [Math.sin(p) * Math.sin(a), Math.cos(p), Math.sin(p) * Math.cos(a)];
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2], middle = [target.x, target.y, target.z], far = height / 2 / Math.tan((fov * Math.PI) / 360), own = distance + dot(middle, toward);
  return {
    toward,
    middle: [midX, midY],
    seen(at) {
      const v = at.map((w, k) => w - middle[k]), scale = far / Math.max(1e-6 * distance, distance - dot(v, toward));
      return [midX + dot(v, right) * scale, midY - dot(v, up) * scale];
    },
    at([x, y]) {
      const across = ((x - midX) / far) * own, high = ((midY - y) / far) * own, deep = distance - own;
      return middle.map((w, k) => w + across * right[k] + high * up[k] + deep * toward[k]);
    },
  };
}

/**
 * The picture of a drawing on a coarse grid: how much of it there is in each cell (`at`) and in a box (`sum`, in cells), and how many cells of a box lie on what counts for the most in it, the drawing proper (`own`). `parts`: [{ position, index, weight, scale, by }], a corner
 * a place of `position`, `scale` times as large and moved `by`; or, with `lines` in place of the two, pieces of line, both ends of each. `seen`: as `viewOf` has it.
 */
export function* drawnOn(parts, seen, width, height) {
  const cols = Math.ceil(width / GRID), rows = Math.ceil(height / GRID), much = new Float32Array(cols * rows);
  for (const { position, index, lines, weight, scale = 1, by = [0, 0, 0] } of parts) {
    if (lines) {
      const end = (i) => seen([lines[i] * scale + by[0], lines[i + 1] * scale + by[1], lines[i + 2] * scale + by[2]]).map((v) => v / GRID);
      for (let i = 0; i < lines.length; i += 6) {
        const a = end(i), b = end(i + 3), on = within(a, b, { left: 0, top: 0, right: cols - 1e-6, bottom: rows - 1e-6 });
        if (on) for (let k = 0, steps = Math.ceil(2 * (on[1] - on[0]) * Math.hypot(b[0] - a[0], b[1] - a[1])) || 1; k <= steps; k++) {
          const t = on[0] + ((on[1] - on[0]) * k) / steps, cell = Math.floor(a[1] + (b[1] - a[1]) * t) * cols + Math.floor(a[0] + (b[0] - a[0]) * t);
          if (much[cell] < weight) much[cell] = weight;
        }
        if (i % 3000 === 2994) yield;
      }
      continue;
    }
    const n = position.length / 3, flat = new Float32Array(2 * n);
    for (let i = 0; i < n; i++) {
      const [x, y] = seen([position[3 * i] * scale + by[0], position[3 * i + 1] * scale + by[1], position[3 * i + 2] * scale + by[2]]);
      flat[2 * i] = x / GRID;
      flat[2 * i + 1] = y / GRID;
      if (i % 1000 === 999) yield;
    }
    for (let f = 0; f < index.length; f += 3) {
      const a = 2 * index[f], b = 2 * index[f + 1], c = 2 * index[f + 2], ax = flat[a], ay = flat[a + 1], bx = flat[b], by = flat[b + 1], cx = flat[c], cy = flat[c + 1];
      const left = Math.max(0, Math.floor(Math.min(ax, bx, cx))), top = Math.max(0, Math.floor(Math.min(ay, by, cy))), right = Math.min(cols - 1, Math.floor(Math.max(ax, bx, cx))), foot = Math.min(rows - 1, Math.floor(Math.max(ay, by, cy)));
      const small = right - left < 2 && foot - top < 2, det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
      for (let j = top; j <= foot; j++) for (let i = left; i <= right; i++) {
        const x = i + 0.5 - ax, y = j + 0.5 - ay, s = (x * (cy - ay) - y * (cx - ax)) / det, t = (y * (bx - ax) - x * (by - ay)) / det;
        if ((small || (s >= -0.05 && t >= -0.05 && s + t <= 1.05)) && much[j * cols + i] < weight) much[j * cols + i] = weight;
      }
      if (f % 3000 === 0) yield;
    }
  }
  const most = Math.max(...parts.map(({ weight }) => weight));
  // What counts for less than one is what lies round the drawing proper: a leg beside it is kept clear of, and a chest that fills the picture is the ground to write on.
  const round = much.reduce((sum, one) => sum + (one > 0 && one < 1 ? 1 : 0), 0) / much.length;
  for (let i = 0; i < much.length; i++) if (much[i] < 1) much[i] *= 1 - round;
  // Summed from the corner, so that a box costs four looks, however large.
  const all = new Float64Array((cols + 1) * (rows + 1)), cell = (v, most) => Math.min(most, Math.max(0, v));
  for (let j = 0; j < rows; j++) for (let i = 0, row = 0; i < cols; i++) all[(j + 1) * (cols + 1) + i + 1] = all[j * (cols + 1) + i + 1] + (row += much[j * cols + i]);
  return {
    at: (x, y) => (x < 0 || y < 0 || x >= width || y >= height ? 0 : much[Math.floor(y / GRID) * cols + Math.floor(x / GRID)]),
    own(box) {
      let cells = 0;
      for (let j = Math.max(0, Math.floor(box.top / GRID)); j < Math.min(rows, Math.ceil(box.bottom / GRID)); j++) for (let i = Math.max(0, Math.floor(box.left / GRID)); i < Math.min(cols, Math.ceil(box.right / GRID)); i++) cells += much[j * cols + i] >= most;
      return cells;
    },
    sum(box) {
      const [left, right] = [cell(Math.floor(box.left / GRID), cols), cell(Math.ceil(box.right / GRID), cols)], [top, foot] = [cell(Math.floor(box.top / GRID), rows) * (cols + 1), cell(Math.ceil(box.bottom / GRID), rows) * (cols + 1)];
      return all[foot + right] - all[foot + left] - all[top + right] + all[top + left];
    },
  };
}

/** Pieces of work done one after the other at once, and what they come to. */
export function whole(pieces) {
  for (;;) { const { done, value } = pieces.next(); if (done) return value; }
}

/** Whether two boxes stand `room` or more from each other. */
export const apart = (a, b, room = EDGE) => a.right + room <= b.left || b.right + room <= a.left || a.bottom + room <= b.top || b.bottom + room <= a.top;

/**
 * The best place for a plate `wide` by `tall`: { left, top, right, bottom }, or null where there is none. `free`: the part of the page it may stand in; `clear`: boxes it keeps
 * clear of; `near`: where it would stand, all else alike. With `to` ({ x, y, r }: a ring) a line leads from the ring to it, and that crosses as little of the drawing as
 * it can: where the ring lies on it, it comes in over its nearest edge.
 */
export function* placeFor({ wide, tall, drawn, free, clear = [], near = null, to = null }) {
  let best = null, looked = 0;
  // Places a step apart, and those against the cards, which a step may pass over: between two of them there may be just room enough.
  const cards = clear.filter(({ left, right }) => right - left > STEP), along = (from, to, step, edges) => {
    const all = edges.filter((at) => at >= from && at <= to);
    for (let at = from; at <= to; at += step) all.push(at);
    return all.sort((a, b) => a - b);
  };
  const tops = along(free.top, free.bottom - tall, STEP / 2, cards.flatMap((card) => [card.bottom + EDGE, card.top - EDGE - tall])), lefts = along(free.left, free.right - wide, STEP, cards.flatMap((card) => [card.right + EDGE, card.left - EDGE - wide]));
  for (const top of tops) for (const left of lefts) {
    const box = { left, top, right: left + wide, bottom: top + tall };
    if (++looked % 250 === 0) yield;
    if (clear.some((other) => !apart(box, other))) continue;
    let cost = 3 * drawn.sum(box);
    if (near) cost += Math.hypot((left + box.right) / 2 - near[0], (top + box.bottom) / 2 - near[1]) / 30;
    if (to) {
      const end = [Math.min(Math.max(to.x, left + 12), box.right - 12), to.y > (top + box.bottom) / 2 ? box.bottom : top], long = Math.hypot(end[0] - to.x, end[1] - to.y);
      if (long < to.r + 26 || (to.x > left - to.r - 4 && to.x < box.right + to.r + 4 && to.y > top - to.r - 4 && to.y < box.bottom + to.r + 4)) continue;
      cost += long / 14;
      if (best && cost >= best.cost) continue;
      for (let gone = to.r + 4; gone < long; gone += GRID / 2) cost += 3 * Math.min(1, drawn.at(to.x + ((end[0] - to.x) * gone) / long, to.y + ((end[1] - to.y) * gone) / long));
      if (clear.some((other) => within([to.x, to.y], end, other))) cost += 40;
    }
    if (!best || cost < best.cost) best = { ...box, cost };
  }
  return best;
}

/** How much of a line from `a` to `b` lies in a box: from where to where, as shares of it, or null for none. */
function within(a, b, { left, top, right, bottom }) {
  let [from, to] = [0, 1];
  for (const [k, low, high] of [[0, left, right], [1, top, bottom]]) {
    const way = b[k] - a[k];
    if (Math.abs(way) < 1e-9) { if (a[k] < low || a[k] > high) return null; continue; }
    const [s, t] = [(low - a[k]) / way, (high - a[k]) / way].sort((x, y) => x - y);
    [from, to] = [Math.max(from, s), Math.min(to, t)];
  }
  return from <= to ? [from, to] : null;
}
