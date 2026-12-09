// A straight seam between two places, as the spatial replay's view draws it (junctions@1; docs/spatial_replay_v2/SURFACES.md,
// "A junction's seam"): a thin rod from one end to the other, the picture's own width, and, where a quantity that is
// `directed` colours it, a flat dart at its middle pointing the way the quantity counts positive. One rule for both of
// the ways a run states a seam: a shape of kind `segment` (spatial_kinds.js, SegmentKind) and the `seam` column of a
// population of junctions (spatial_sheet.js, SeamRods), so that a seam stated either way is drawn the same.

import * as T from "../three.js";
import { toPicture } from "./spatial_forms.js";

/** A polyline's thickness in the picture, which a line has none of in the run; a segment's rod is half as thick again. */
export const LINE = 0.045;
export const ROD = LINE * 1.5;
/** Its dart's length along it and width across it, in rods, and how far above the rod's top (and below its bottom) it lies. */
export const ROD_DART = Object.freeze({ length: 5, width: 3.5, lift: 0.1 });

const FLAT = new T.Vector3(), ACROSS = new T.Vector3(), BASIS = new T.Matrix4(); // a segment's turn, found in place

/**
 * Where a seam from `a` to `b` (three numbers each, in `frame`) stands in the picture, about `origin` at `scale`: its middle
 * into `at`, and into `turn` the frame's turn times a unit form's +y onto the way from `a` to `b` and its +z onto the
 * frame's +z made square to that way (its +x where the seam runs along z): the dart's flat side. `along` and `align` are
 * the caller's scratch. Nothing is made.
 */
export function seamTurn(frame, a, b, origin, scale, at, turn, along, align) {
  const q = frame.orientation;
  toPicture(frame, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2, origin, scale, at);
  along.set(b[0] - a[0], b[1] - a[1], b[2] - a[2]).normalize();
  FLAT.set(-along.z * along.x, -along.z * along.y, 1 - along.z * along.z);
  if (FLAT.lengthSq() < 1e-12) FLAT.set(1 - along.x * along.x, -along.x * along.y, -along.x * along.z);
  FLAT.normalize();
  BASIS.makeBasis(ACROSS.crossVectors(along, FLAT), along, FLAT);
  turn.set(q[0], q[1], q[2], q[3]).multiply(align.setFromRotationMatrix(BASIS));
}

/** The size of a seam's rod (`dart` false) or of its dart, into `size`: the rod `length` long in the picture. */
export function seamSize(dart, length, size) {
  return dart ? size.set(ROD * ROD_DART.width, ROD * ROD_DART.length, 2 * ROD * (1 + ROD_DART.lift)) : size.set(ROD, length, ROD);
}
