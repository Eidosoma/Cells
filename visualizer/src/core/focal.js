// How many pixels of the screen one unit across covers at one unit of depth before a perspective camera, read from the
// camera's own projection, so that the stage's view offset is taken in (core/stage.js, applyInsets): the offset that
// moves the picture to the room the page's cards leave changes nothing of it, and the one that draws the whole window's
// picture smaller into that room (a camera preset's picture: src/lenses/spatial_presets.js) makes it as much smaller.
// Without an offset, or with one that only moves the picture, it is height / (2 tan(fov / 2)), the number each caller
// worked out from the field of view before.

/** Pixels per unit at unit depth, for a picture `height` pixels high. */
export function focalOf(camera, height) {
  return (camera.projectionMatrix.elements[5] * height) / 2;
}
