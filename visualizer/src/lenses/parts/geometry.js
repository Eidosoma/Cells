// Small pieces of geometry the cell's builders share (cell_parts.js and the part modules in
// this folder): a repeatable stream of chance, copies of one shape, dots, flat fans and bands,
// and places picked at random on a surface. Moved here unchanged from cell_parts.js, so that
// every module draws them the same way.

import * as THREE from "../../three.js";

/** A small repeatable random source, so the cell looks the same on every load. */
export function seeded(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A direction at random, evenly over the sphere: two draws from the stream. */
export function unit(random) {
  const z = random() * 2 - 1, angle = random() * Math.PI * 2, r = Math.sqrt(1 - z * z);
  return new THREE.Vector3(r * Math.cos(angle), z, r * Math.sin(angle));
}

export const UP = new THREE.Vector3(0, 1, 0);
export const along = (direction) => new THREE.Quaternion().setFromUnitVectors(UP, direction.clone().normalize());
export const radial = (angle) => new THREE.Vector3(Math.cos(angle), 0, Math.sin(angle));
export const turnY = (angle) => new THREE.Quaternion().setFromAxisAngle(UP, angle);

/** Many copies of one shape, each at a position, turned by a quaternion or along a direction. */
export function instanced(geometry, material, placements) {
  const mesh = new THREE.InstancedMesh(geometry, material, placements.length);
  const matrix = new THREE.Matrix4(), scale = new THREE.Vector3(), none = new THREE.Quaternion();
  placements.forEach((placement, index) => {
    scale.setScalar(placement.scale ?? 1);
    matrix.compose(placement.position, placement.turn ?? (placement.direction ? along(placement.direction) : none), scale);
    mesh.setMatrixAt(index, matrix);
  });
  mesh.instanceMatrix.needsUpdate = true;
  return mesh;
}

/**
 * A smooth path (a CatmullRomCurve3 of three points or more) read as three.js reads it, to the bit, by the same sums in the
 * same order: `point(t, into, at)` writes the point at `t` of it (getPoint), and `spread(n)` gives the `t` of n + 1 points
 * evenly spaced along it (getUtoTmapping). three.js makes the path's cubic anew, with objects, for every point it is asked
 * for; here each stretch's is worked out once, and no object is made for a point.
 */
function reading(path) {
  const { points, tension } = path, count = points.length, stretches = path.closed ? count : count - 1, uniform = path.curveType === "catmullrom", power = path.curveType === "chordal" ? 0.5 : 0.25;
  // Each stretch's cubic in x, y and z: c0 + c1 w + c2 w^2 + c3 w^3 (CatmullRomCurve3, getPoint).
  const cubic = new Float64Array(12 * stretches), first = new THREE.Vector3(), last = new THREE.Vector3();
  for (let k = 0; k < stretches; k++) {
    const p0 = path.closed || k > 0 ? points[(k - 1 + count) % count] : first.subVectors(points[0], points[1]).add(points[0]);
    const p1 = points[k], p2 = points[(k + 1) % count];
    const p3 = path.closed || k + 2 < count ? points[(k + 2) % count] : last.subVectors(points[count - 1], points[count - 2]).add(points[count - 1]);
    let d0 = 1, d1 = 1, d2 = 1;
    if (!uniform) {
      d0 = Math.pow(p0.distanceToSquared(p1), power);
      d1 = Math.pow(p1.distanceToSquared(p2), power);
      d2 = Math.pow(p2.distanceToSquared(p3), power);
      if (d1 < 1e-4) d1 = 1;
      if (d0 < 1e-4) d0 = d1;
      if (d2 < 1e-4) d2 = d1;
    }
    for (let axis = 0; axis < 3; axis++) {
      const x0 = p0.getComponent(axis), x1 = p1.getComponent(axis), x2 = p2.getComponent(axis), x3 = p3.getComponent(axis);
      const t1 = uniform ? tension * (x2 - x0) : ((x1 - x0) / d0 - (x2 - x0) / (d0 + d1) + (x2 - x1) / d1) * d1;
      const t2 = uniform ? tension * (x3 - x1) : ((x2 - x1) / d1 - (x3 - x1) / (d1 + d2) + (x3 - x2) / d2) * d1;
      cubic.set([x1, t1, -3 * x1 + 3 * x2 - 2 * t1 - t2, 2 * x1 - 2 * x2 + t1 + t2], 12 * k + 4 * axis);
    }
  }
  // The point at `t` of the path, into `into` from `at` on (numbers kept in an array, never a box made for one).
  const point = (t, into, at) => {
    const p = stretches * t;
    let k = Math.floor(p), w = p - k;
    if (path.closed) k %= count;
    else if (w === 0 && k === count - 1) (k = count - 2), (w = 1);
    const o = 12 * k, w2 = w * w, w3 = w2 * w;
    into[at] = cubic[o] + cubic[o + 1] * w + cubic[o + 2] * w2 + cubic[o + 3] * w3;
    into[at + 1] = cubic[o + 4] + cubic[o + 5] * w + cubic[o + 6] * w2 + cubic[o + 7] * w3;
    into[at + 2] = cubic[o + 8] + cubic[o + 9] * w + cubic[o + 10] * w2 + cubic[o + 11] * w3;
  };
  const spread = (segments) => {
    // How far along the path each of its even steps lies (Curve, getLengths), and from it each place.
    const steps = path.arcLengthDivisions, lengths = new Float64Array(steps + 1), places = new Float64Array(segments + 1), pair = new Float64Array(6);
    point(0, pair, 0);
    for (let n = 1; n <= steps; n++) {
      const now = n & 1 ? 3 : 0, was = 3 - now;
      point(n / steps, pair, now);
      const dx = pair[now] - pair[was], dy = pair[now + 1] - pair[was + 1], dz = pair[now + 2] - pair[was + 2];
      lengths[n] = lengths[n - 1] + Math.sqrt(dx * dx + dy * dy + dz * dz);
    }
    for (let i = 0; i <= segments; i++) {
      const target = (i / segments) * lengths[steps];
      let low = 0, high = steps;
      while (low <= high) {
        const middle = (low + high) >> 1, over = lengths[middle] - target;
        if (over < 0) low = middle + 1;
        else if (over > 0) high = middle - 1;
        else {
          high = middle;
          break;
        }
      }
      places[i] = lengths[high] === target ? high / steps : (high + (target - lengths[high]) / (lengths[high + 1] - lengths[high])) / steps;
    }
    return places;
  };
  return { point, spread };
}

/** `count` + 1 points evenly spaced along a CatmullRomCurve3: its getSpacedPoints, to the bit (`reading`). */
export function spaced(path, count) {
  const { point, spread } = reading(path), at = new Float64Array(3);
  return Array.from(spread(count), (t) => (point(t, at, 0), new THREE.Vector3().fromArray(at)));
}

/**
 * One tube about a smooth path (a CatmullRomCurve3), written into `position` and `normal` from vertex `at` on: to the bit
 * what three.js's TubeGeometry makes of it (`reading`), which asks for each ring's place three times over, with objects for
 * each: a bacterium's few hundred strings of ribosomes (cell_structures.js) were most of what a cell took to build.
 */
function writeTube(path, segments, radius, around, closed, position, normal, at) {
  const { point, spread } = reading(path), places = spread(segments), pair = new Float64Array(6), first = new THREE.Vector3(), last = new THREE.Vector3();
  // Each ring's frame (computeFrenetFrames): the way the path runs there, and a normal carried along it with no twist of its own.
  const ways = new Float64Array(3 * (segments + 1)), sides = new Float64Array(3 * (segments + 1));
  for (let i = 0; i <= segments; i++) {
    point(Math.max(0, places[i] - 0.0001), pair, 0);
    point(Math.min(1, places[i] + 0.0001), pair, 3);
    const dx = pair[3] - pair[0], dy = pair[4] - pair[1], dz = pair[5] - pair[2], per = 1 / (Math.sqrt(dx * dx + dy * dy + dz * dz) || 1);
    ways[3 * i] = dx * per;
    ways[3 * i + 1] = dy * per;
    ways[3 * i + 2] = dz * per;
  }
  const way = first.fromArray(ways), size = [Math.abs(way.x), Math.abs(way.y), Math.abs(way.z)], least = size[2] <= Math.min(size[0], size[1]) ? 2 : size[1] <= size[0] ? 1 : 0;
  last.crossVectors(way, new THREE.Vector3().setComponent(least, 1)).normalize();
  new THREE.Vector3().crossVectors(way, last).toArray(sides);
  for (let i = 1; i <= segments; i++) {
    const a = 3 * i, b = a - 3, ax = ways[b], ay = ways[b + 1], az = ways[b + 2], bx = ways[a], by = ways[a + 1], bz = ways[a + 2];
    const x = ay * bz - az * by, y = az * bx - ax * bz, z = ax * by - ay * bx, far = Math.sqrt(x * x + y * y + z * z), per = 1 / far;
    if (far > Number.EPSILON) turnInto(sides, b, a, x * per, y * per, z * per, Math.acos(Math.max(-1, Math.min(1, ax * bx + ay * by + az * bz))));
    else sides.copyWithin(a, b, a);
  }
  if (closed) {
    // A closed tube's last ring meets its first: what the frame turned by on the way is spread over the rings.
    first.fromArray(sides);
    last.fromArray(sides, 3 * segments);
    let twist = Math.acos(THREE.MathUtils.clamp(first.dot(last), -1, 1)) / segments;
    if (new THREE.Vector3().fromArray(ways).dot(first.cross(last)) > 0) twist = -twist;
    for (let a = 3; a <= 3 * segments; a += 3) turnInto(sides, a, a, ways[a], ways[a + 1], ways[a + 2], (twist * a) / 3);
  }
  const sin = new Float64Array(around + 1), cos = new Float64Array(around + 1);
  for (let j = 0; j <= around; j++) (sin[j] = Math.sin((j / around) * Math.PI * 2)), (cos[j] = -Math.cos((j / around) * Math.PI * 2));
  for (let ring = 0, o = 3 * at; ring <= segments; ring++) {
    const i = closed && ring === segments ? 0 : ring, a = 3 * i;
    const tx = ways[a], ty = ways[a + 1], tz = ways[a + 2], nx = sides[a], ny = sides[a + 1], nz = sides[a + 2], bx = ty * nz - tz * ny, by = tz * nx - tx * nz, bz = tx * ny - ty * nx;
    point(places[i], pair, 0);
    const x = pair[0], y = pair[1], z = pair[2];
    for (let j = 0; j <= around; j++, o += 3) {
      let ux = cos[j] * nx + sin[j] * bx, uy = cos[j] * ny + sin[j] * by, uz = cos[j] * nz + sin[j] * bz;
      const per = 1 / (Math.sqrt(ux * ux + uy * uy + uz * uz) || 1);
      (ux *= per), (uy *= per), (uz *= per);
      (normal[o] = ux), (normal[o + 1] = uy), (normal[o + 2] = uz);
      (position[o] = x + radius * ux), (position[o + 1] = y + radius * uy), (position[o + 2] = z + radius * uz);
    }
  }
}

/** The three numbers of `list` at `from`, turned about the unit axis (x, y, z) by `angle`, into `list` at `into` (Matrix4, makeRotationAxis). */
function turnInto(list, from, into, x, y, z, angle) {
  const c = Math.cos(angle), s = Math.sin(angle), t = 1 - c, tx = t * x, ty = t * y, a = list[from], b = list[from + 1], d = list[from + 2];
  // (The matrix's own shift is naught; added, it leaves no naught below naught, as there.)
  list[into] = (tx * x + c) * a + (tx * y - s * z) * b + (tx * z + s * y) * d + 0;
  list[into + 1] = (tx * y + s * z) * a + (ty * y + c) * b + (ty * z - s * x) * d + 0;
  list[into + 2] = (tx * z - s * y) * a + (ty * z + s * x) * b + (t * z * z + c) * d + 0;
}

/** One shape from many tubes of as many sides, each { path, segments, radius } (writeTube): their places, normals and faces. */
export function tubes(list, around, closed = false) {
  const vertices = list.reduce((sum, item) => sum + (item.segments + 1) * (around + 1), 0), faces = list.reduce((sum, item) => sum + 6 * item.segments * around, 0);
  const position = new Float32Array(3 * vertices), normal = new Float32Array(3 * vertices), index = new (vertices > 65535 ? Uint32Array : Uint16Array)(faces);
  let at = 0, o = 0;
  for (const { path, segments, radius } of list) {
    writeTube(path, segments, radius, around, closed, position, normal, at);
    for (let ring = 0; ring < segments; ring++) {
      for (let j = 0; j < around; j++) {
        const a = at + ring * (around + 1) + j, b = a + around + 1;
        (index[o++] = a), (index[o++] = b), (index[o++] = a + 1), (index[o++] = b), (index[o++] = b + 1), (index[o++] = a + 1);
      }
    }
    at += (segments + 1) * (around + 1);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(position, 3));
  geometry.setAttribute("normal", new THREE.BufferAttribute(normal, 3));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  return geometry;
}

/** A TubeGeometry of three.js about a CatmullRomCurve3, to the bit, made as `tubes` makes them: its type and its parameters with it. */
export function tube(path, segments, radius, around, closed = false) {
  const geometry = tubes([{ path, segments, radius }], around, closed), uv = new Float32Array(2 * (segments + 1) * (around + 1));
  for (let ring = 0, o = 0; ring <= segments; ring++) for (let j = 0; j <= around; j++) (uv[o++] = ring / segments), (uv[o++] = j / around);
  geometry.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  geometry.type = "TubeGeometry";
  geometry.parameters = { path, tubularSegments: segments, radius, radialSegments: around, closed };
  return geometry;
}

/** Dots: how things too small to draw as shapes are shown. */
export function dots(points, material) {
  const geometry = new THREE.BufferGeometry();
  const flat = new Float32Array(points.length * 3);
  points.forEach((point, index) => point.toArray(flat, index * 3));
  geometry.setAttribute("position", new THREE.BufferAttribute(flat, 3));
  return new THREE.Points(geometry, material);
}

/** A flat ring-shaped arc standing as a wall: radius, arc length, thickness and height. */
export function arcWall(radius, start, span, thickness, height) {
  const geometry = new THREE.TorusGeometry(radius, thickness / 2, 8, Math.max(24, Math.round(span * 26)), span);
  geometry.scale(1, 1, height / thickness);
  const mesh = new THREE.Mesh(geometry);
  // Lay the arc flat (its plane becomes horizontal), then turn it to its start angle.
  mesh.quaternion.copy(turnY(-start)).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2));
  return mesh;
}

/** A flat shape filling a closed loop of points that lie level, facing up. */
export function fan(points) {
  const centre = points.reduce((sum, point) => sum.add(point), new THREE.Vector3()).multiplyScalar(1 / points.length);
  const geometry = new THREE.BufferGeometry().setFromPoints([centre, ...points]);
  const index = [];
  for (let q = 0; q < points.length; q++) index.push(0, 1 + ((q + 1) % points.length), 1 + q);
  geometry.setIndex(index);
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute(new Array(points.length + 1).fill([0, 1, 0]).flat(), 3));
  return geometry;
}

/** A flat band between two closed loops of as many points, facing up. */
export function band(inner, outer) {
  const count = inner.length;
  const geometry = new THREE.BufferGeometry().setFromPoints([...inner, ...outer]);
  const index = [];
  for (let q = 0; q < count; q++) {
    const next = (q + 1) % count;
    index.push(q, next, count + q, next, count + next, count + q);
  }
  geometry.setIndex(index);
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute(new Array(count * 2).fill([0, 1, 0]).flat(), 3));
  return geometry;
}

/** Picks random places on a surface, evenly by area: each a position and the way the surface faces there. */
export function surfaceSampler(geometry) {
  const position = geometry.attributes.position, normal = geometry.attributes.normal, index = geometry.index;
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  const upTo = [];
  let total = 0;
  for (let start = 0; start < index.count; start += 3) {
    a.fromBufferAttribute(position, index.getX(start));
    b.fromBufferAttribute(position, index.getX(start + 1)).sub(a);
    c.fromBufferAttribute(position, index.getX(start + 2)).sub(a);
    total += b.cross(c).length() / 2;
    upTo.push(total);
  }
  const blend = (attribute, start, u, v) =>
    a.fromBufferAttribute(attribute, index.getX(start)).multiplyScalar(1 - u - v).addScaledVector(b.fromBufferAttribute(attribute, index.getX(start + 1)), u).addScaledVector(c.fromBufferAttribute(attribute, index.getX(start + 2)), v).clone();
  return (random) => {
    const pick = random() * total;
    let low = 0, high = upTo.length - 1;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (upTo[middle] < pick) low = middle + 1;
      else high = middle;
    }
    let u = random(), v = random();
    if (u + v > 1) [u, v] = [1 - u, 1 - v];
    return { position: blend(position, low * 3, u, v), direction: blend(normal, low * 3, u, v).normalize() };
  };
}
