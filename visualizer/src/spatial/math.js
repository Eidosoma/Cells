// Rigid transforms of the spatial replay, in 64-bit numbers (specification, section 7.1).
//
// The convention is the contract's: right-handed coordinates; a quaternion [x, y, z, w] (Hamilton) is an active
// rotation from local coordinates into the parent frame; a translation is expressed in the parent frame; a pose
// holds no scale. So a point goes x_parent = R(q) x_local + p. Nothing here knows of drawing.

/** The identity transform. */
export const IDENTITY = Object.freeze({ position: Object.freeze([0, 0, 0]), orientation: Object.freeze([0, 0, 0, 1]) });

/** The rotation a then b is `multiply(b, a)`: the product applies its right factor first. */
export function multiply(a, b) {
  const [ax, ay, az, aw] = a, [bx, by, bz, bw] = b;
  return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz];
}

/** A vector turned by a unit quaternion: q v q*. */
export function rotate(q, v) {
  const [x, y, z, w] = q, [vx, vy, vz] = v;
  // t = 2 q_v × v;  v' = v + w t + q_v × t
  const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
  return [vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx)];
}

/** The quaternion of a right-handed turn by `angle` radians about a unit `axis`. */
export function axisAngle(axis, angle) {
  const half = angle / 2, s = Math.sin(half);
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(half)];
}

/** The transform of a child in its grandparent's frame: `outer` takes the parent's coordinates on, `inner` the child's. */
export function compose(outer, inner) {
  const turned = rotate(outer.orientation, inner.position);
  return { position: [turned[0] + outer.position[0], turned[1] + outer.position[1], turned[2] + outer.position[2]], orientation: multiply(outer.orientation, inner.orientation) };
}

/**
 * `compose` into typed arrays, with the same operations in the same order (so the same 64 bits): the outer transform's
 * place at `op[oi..]` and turn at `oq[oqi..]`, the inner's at `ip[ii..]` and `iq[iqi..]`, written to `pp[pi..]` and
 * `pq[pqi..]`. The output may not overlap the inputs. Nothing is made.
 */
export function composeInto(op, oi, oq, oqi, ip, ii, iq, iqi, pp, pi, pq, pqi) {
  const x = oq[oqi], y = oq[oqi + 1], z = oq[oqi + 2], w = oq[oqi + 3], vx = ip[ii], vy = ip[ii + 1], vz = ip[ii + 2];
  const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
  pp[pi] = vx + w * tx + (y * tz - z * ty) + op[oi];
  pp[pi + 1] = vy + w * ty + (z * tx - x * tz) + op[oi + 1];
  pp[pi + 2] = vz + w * tz + (x * ty - y * tx) + op[oi + 2];
  const bx = iq[iqi], by = iq[iqi + 1], bz = iq[iqi + 2], bw = iq[iqi + 3];
  pq[pqi] = w * bx + x * bw + y * bz - z * by;
  pq[pqi + 1] = w * by - x * bz + y * bw + z * bx;
  pq[pqi + 2] = w * bz + x * by - y * bx + z * bw;
  pq[pqi + 3] = w * bw - x * bx - y * by - z * bz;
}

/**
 * `phaseAttachment` into typed arrays (T_mount * Rot(axis_in_mount, phase) * T_rest), its place at `pp[pi..]` and its turn
 * at `pq[pqi..]`, with the same operations in the same order. `scratch` is a Float64Array of 14 the caller keeps.
 */
export function phaseAttachmentInto(attachment, phase, pp, pi, pq, pqi, scratch) {
  const half = phase / 2, s = Math.sin(half), axis = attachment.axis_in_mount;
  // [0..2] a place of zero, [3..6] the turn about the axis, [7..9] and [10..13] the turned rest.
  scratch[0] = 0;
  scratch[1] = 0;
  scratch[2] = 0;
  scratch[3] = axis[0] * s;
  scratch[4] = axis[1] * s;
  scratch[5] = axis[2] * s;
  scratch[6] = Math.cos(half);
  const rest = attachment.rest, mount = attachment.mount;
  composeInto(scratch, 0, scratch, 3, rest.position, 0, rest.orientation, 0, scratch, 7, scratch, 10);
  composeInto(mount.position, 0, mount.orientation, 0, scratch, 7, scratch, 10, pp, pi, pq, pqi);
}

/** A point of a frame, in its parent's coordinates. */
export function apply(transform, point) {
  const turned = rotate(transform.orientation, point);
  return [turned[0] + transform.position[0], turned[1] + transform.position[1], turned[2] + transform.position[2]];
}

/**
 * The transform of a phase attachment at a phase (section 7.4): T_mount * Rot(axis_in_mount, phase) * T_rest. A positive
 * phase is a right-handed turn about the axis.
 */
export function phaseAttachment(attachment, phase) {
  return compose(attachment.mount, compose({ position: [0, 0, 0], orientation: axisAngle(attachment.axis_in_mount, phase) }, attachment.rest));
}

export const norm = (values) => Math.sqrt(values.reduce((sum, value) => sum + value * value, 0));

/**
 * The point a fraction `u` of the way along the great arc from one unit vector to another, of any length (section
 * 9.2): null where the two are opposite, since then no one arc joins them. The angle between them is taken as
 * 2 atan2(|a - b|, |a + b|), which keeps its precision where they are close.
 */
export function arc(a, b, u) {
  const apart = norm(a.map((value, k) => value - b[k])), together = norm(a.map((value, k) => value + b[k]));
  if (together <= 1e-9) return null;
  const angle = 2 * Math.atan2(apart, together);
  if (angle === 0) return [...a];
  const s = Math.sin(angle), wa = Math.sin((1 - u) * angle) / s, wb = Math.sin(u * angle) / s;
  return a.map((value, k) => wa * value + wb * b[k]);
}

/**
 * Shortest-arc interpolation of two unit quaternions [x, y, z, w] (section 9.2): q and -q are one orientation, so the
 * second is taken on the first's side before the arc is followed. `u` is 0 at `a` and 1 at `b`.
 */
export function slerp(a, b, u) {
  const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  return arc(a, dot < 0 ? b.map((value) => -value) : b, u);
}

/**
 * `arc` of the `width` numbers of `a` from `ai` and of `b` from `bi` (3, a direction), or `slerp` of them (4, a
 * quaternion), written into `out` from `oi`, with nothing made: the same operations in the same order on 64-bit numbers,
 * so the same bits, for a track of many entities read at once (a population's, revision 2.0, step 5). False where `arc`
 * gives null, and `out` is then not written.
 */
export function arcInto(a, ai, b, bi, width, u, out, oi) {
  let flip = 1;
  if (width === 4 && a[ai] * b[bi] + a[ai + 1] * b[bi + 1] + a[ai + 2] * b[bi + 2] + a[ai + 3] * b[bi + 3] < 0) flip = -1;
  let apart = 0, together = 0;
  for (let c = 0; c < width; c += 1) {
    const x = a[ai + c], y = flip * b[bi + c], less = x - y, more = x + y;
    apart += less * less;
    together += more * more;
  }
  together = Math.sqrt(together);
  if (together <= 1e-9) return false;
  const angle = 2 * Math.atan2(Math.sqrt(apart), together);
  if (angle === 0) {
    for (let c = 0; c < width; c += 1) out[oi + c] = a[ai + c];
    return true;
  }
  const s = Math.sin(angle), wa = Math.sin((1 - u) * angle) / s, wb = Math.sin(u * angle) / s;
  for (let c = 0; c < width; c += 1) out[oi + c] = wa * a[ai + c] + wb * (flip * b[bi + c]);
  return true;
}
