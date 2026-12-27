// Where the words beside an organ or a body stand: off the drawing, clear of the page's cards and of each other, and near what they say it of. Worked out once for a stop as
// its camera sees it, in the page's pixels; in the world the words then hold their place, as everything drawn does.

const GRID = 12, STEP = 24, EDGE = 10;

/** What the camera of a stop sees: a place in the world to the page's pixels, and back to the plane across the view that holds the world's middle (there lies the sheet). */
export function viewOf({ target, distance, azimuth: a, polar: p }, fov, width, height) {
  const right = [Math.cos(a), 0, -Math.sin(a)], up = [-Math.cos(p) * Math.sin(a), Math.sin(p), -Math.cos(p) * Math.cos(a)], toward = [Math.sin(p) * Math.sin(a), Math.cos(p), Math.sin(p) * Math.cos(a)];
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2], middle = [target.x, target.y, target.z], far = height / 2 / Math.tan((fov * Math.PI) / 360), own = distance + dot(middle, toward);
  return {
    toward,
    seen(at) {
      const v = at.map((w, k) => w - middle[k]), scale = far / Math.max(1e-6 * distance, distance - dot(v, toward));
      return [width / 2 + dot(v, right) * scale, height / 2 - dot(v, up) * scale];
    },
    at([x, y]) {
      const across = ((x - width / 2) / far) * own, high = ((height / 2 - y) / far) * own, deep = distance - own;
      return middle.map((w, k) => w + across * right[k] + high * up[k] + deep * toward[k]);
    },
  };
}

/** The picture of a drawing on a coarse grid: how much of it there is in each cell. `parts`: [{ corners, index, weight }], a corner a place in the world; `seen`: as `viewOf` has it. */
export function drawnOn(parts, seen, width, height) {
  const cols = Math.ceil(width / GRID), rows = Math.ceil(height / GRID), much = new Float32Array(cols * rows);
  for (const { corners, index, weight } of parts) {
    const flat = corners.map(seen);
    for (let f = 0; f < index.length; f += 3) {
      const [a, b, c] = [flat[index[f]], flat[index[f + 1]], flat[index[f + 2]]].map(([x, y]) => [x / GRID, y / GRID]), det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
      const from = [0, 1].map((k) => Math.max(0, Math.floor(Math.min(a[k], b[k], c[k])))), to = [Math.min(cols - 1, Math.floor(Math.max(a[0], b[0], c[0]))), Math.min(rows - 1, Math.floor(Math.max(a[1], b[1], c[1])))];
      for (let j = from[1]; j <= to[1]; j++) for (let i = from[0]; i <= to[0]; i++) {
        const x = i + 0.5 - a[0], y = j + 0.5 - a[1], s = (x * (c[1] - a[1]) - y * (c[0] - a[0])) / det, t = (y * (b[0] - a[0]) - x * (b[1] - a[1])) / det;
        if (to[0] - from[0] < 2 && to[1] - from[1] < 2 ? true : s >= -0.05 && t >= -0.05 && s + t <= 1.05) much[j * cols + i] = Math.max(much[j * cols + i], weight);
      }
    }
  }
  return { cols, rows, much, at: (x, y) => (x < 0 || y < 0 || x >= width || y >= height ? 0 : much[Math.floor(y / GRID) * cols + Math.floor(x / GRID)]) };
}

const apart = (a, b, room = EDGE) => a.right + room <= b.left || b.right + room <= a.left || a.bottom + room <= b.top || b.bottom + room <= a.top;

/**
 * The best place for a plate `wide` by `tall`: { left, top, right, bottom }, or null where there is none. `free`: the part of the page it may stand in; `clear`: boxes it keeps
 * clear of; `near`: where it would stand, all else alike. With `to` ({ x, y, r }: a ring) a line leads from the ring to it, and that too keeps off the drawing.
 */
export function placeFor({ wide, tall, drawn, free, clear = [], near = null, to = null }) {
  let best = null;
  for (let top = free.top; top + tall <= free.bottom; top += STEP / 2) for (let left = free.left; left + wide <= free.right; left += STEP) {
    const box = { left, top, right: left + wide, bottom: top + tall };
    if (clear.some((other) => !apart(box, other))) continue;
    let cost = 0;
    for (let y = top; y < box.bottom + GRID / 2; y += GRID) for (let x = left; x < box.right + GRID / 2; x += GRID) cost += 3 * drawn.at(x, y);
    if (near) cost += Math.hypot((left + box.right) / 2 - near[0], (top + box.bottom) / 2 - near[1]) / 30;
    if (to) {
      const end = [Math.min(Math.max(to.x, left + 12), box.right - 12), to.y > (top + box.bottom) / 2 ? box.bottom : top], long = Math.hypot(end[0] - to.x, end[1] - to.y);
      if (long < to.r + 26 || (to.x > left - to.r - 4 && to.x < box.right + to.r + 4 && to.y > top - to.r - 4 && to.y < box.bottom + to.r + 4)) continue;
      cost += long / 14;
      for (let gone = to.r + 4; gone < long; gone += GRID / 2) cost += drawn.at(to.x + ((end[0] - to.x) * gone) / long, to.y + ((end[1] - to.y) * gone) / long);
      if (clear.some((other) => crosses([to.x, to.y], end, other))) cost += 40;
    }
    if (!best || cost < best.cost) best = { ...box, cost };
  }
  return best;
}

/** Whether a line from `a` to `b` goes through a box. */
function crosses(a, b, { left, top, right, bottom }) {
  let [from, to] = [0, 1];
  for (const [k, low, high] of [[0, left, right], [1, top, bottom]]) {
    const way = b[k] - a[k];
    if (Math.abs(way) < 1e-9) { if (a[k] < low || a[k] > high) return false; continue; }
    const [s, t] = [(low - a[k]) / way, (high - a[k]) / way].sort((x, y) => x - y);
    [from, to] = [Math.max(from, s), Math.min(to, t)];
  }
  return from < to;
}
