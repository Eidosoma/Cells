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
