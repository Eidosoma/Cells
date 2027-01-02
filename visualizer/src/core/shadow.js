// The sun's shadow fitted to what is looked at, for a view that stands still (the Machines shelves above Standard; the
// Cell view's own shadows, core/key_shade.js, are laid with the same sums).
//
// The shadow map is one square picture taken from the sun, so how fine and how soft a shadow is follows from how
// much of the scene that picture holds. `fitShadow` gives it the room looked at and no more, and has it drawn
// again only when asked: a shelf stands still, so its shadows need no drawing while the camera turns.
//
// The spatial replays set the same sun by hand (src/lenses/spatial.js) and are not touched: what a view changed here
// it gives back (`keepSun`).

import * as THREE from "../three.js";

const UP = new THREE.Vector3(0, 1, 0);

/** The eight corners of a box. */
const cornersOf = ({ min, max }) => Array.from({ length: 8 }, (_, at) => new THREE.Vector3(at & 1 ? max.x : min.x, at & 2 ? max.y : min.y, at & 4 ? max.z : min.z));

/**
 * Sets the sun's shadow to hold `region` (a box, in the scene's units), with everything of `scene` that can throw a
 * shadow into it. `direction` points from the scene to the sun. `soft` is how wide a shadow's edge is, on each side,
 * as a share of the room held; `map` the side of the shadow's picture, in texels. Returns the side of the room held.
 */
export function fitShadow(sun, { region, scene = region, direction, map = 2048, soft = 0.0025 }) {
  const way = direction.clone().normalize();
  const middle = region.getCenter(new THREE.Vector3());
  // The camera of a directional light looks along the light with the world's up: across and along its picture are these.
  const right = new THREE.Vector3().crossVectors(UP, way);
  if (right.lengthSq() < 1e-8) right.set(1, 0, 0);
  right.normalize();
  const up = new THREE.Vector3().crossVectors(way, right);
  let half = 1e-6, near = Infinity, far = -Infinity;
  for (const corner of cornersOf(region)) {
    corner.sub(middle);
    half = Math.max(half, Math.abs(corner.dot(right)), Math.abs(corner.dot(up)));
  }
  for (const box of [scene, region]) for (const corner of cornersOf(box)) {
    const along = corner.sub(middle).dot(way);
    near = Math.min(near, along);
    far = Math.max(far, along);
  }
  const { shadow } = sun, room = far - near, stand = far + 0.05 * room + 1e-3;
  sun.position.copy(middle).addScaledVector(way, stand);
  sun.target.position.copy(middle);
  sun.target.updateMatrixWorld?.();
  Object.assign(shadow.camera, { left: -half, right: half, top: half, bottom: -half, near: 0, far: stand - near + 0.05 * room + 1e-3 });
  shadow.camera.updateProjectionMatrix();
  if (shadow.mapSize.x !== map || shadow.mapSize.y !== map) {
    shadow.mapSize.set(map, map);
    dropMap(shadow);
  }
  // The edge's width in texels; a surface is read a little off itself, by half the edge, so that it does not shade itself.
  shadow.radius = Math.max(1, soft * map);
  shadow.normalBias = soft * half;
  shadow.bias = (-0.25 * soft * half) / shadow.camera.far;
  shadow.needsUpdate = true;
  return 2 * half;
}

/** Places evenly spread over a disc one across, as a sunflower's seeds lie, moved so that their middle is the disc's own. */
export function discOf(count) {
  const places = Array.from({ length: count }, (_, index) => [Math.sqrt((index + 0.5) / count), index * Math.PI * (3 - Math.sqrt(5))]).map(([out, turn]) => [out * Math.cos(turn), out * Math.sin(turn)]);
  const [x, y] = [0, 1].map((axis) => places.reduce((sum, place) => sum + place[axis] / count, 0));
  return places.map((place) => [place[0] - x, place[1] - y]);
}

/**
 * The sun as several lamps round its middle, as one large lamp is: their light together falls exactly as the one's does on every
 * surface that faces them all (the vectors add up to it), and so on the trays. `apart` is how far each stands from the middle, as a
 * share of the way to it. Returns the vector of each, its length how bright it is.
 */
export function lampsOf(direction, count, apart) {
  if (!(count > 1)) return [direction.clone()];
  const across = new THREE.Vector3().crossVectors(UP, direction).normalize(), up = new THREE.Vector3().crossVectors(direction, across).normalize(), far = apart * direction.length();
  return discOf(count).map(([x, y]) => direction.clone().addScaledVector(across, far * x).addScaledVector(up, far * y).divideScalar(count));
}

/** The shadow's picture let go: three.js makes one of the size now asked for when it next draws it. */
function dropMap(shadow) {
  shadow.map?.dispose();
  shadow.map = null;
}

/**
 * three.js draws a lamp's shadow with a colour of four bytes beside its depth, and only the depth is ever read: a colour of one byte takes its
 * place, beside the same depth. Called as three.js lays the lamp's camera (core/shadow_patches.js), when a picture it has just made, at first or for
 * another size or kind of shadow, has yet to reach the graphics card. The kind whose shadow is its colour keeps it.
 */
export function slim(shadow) {
  const { map } = shadow;
  if (!map?.depthTexture || map.texture.format !== THREE.RGBAFormat) return;
  const { width, height, depthTexture } = map;
  map.depthTexture = null; // it is the other's from here on, and goes with that one
  map.dispose();
  shadow.map = new THREE.WebGLRenderTarget(width, height, { depthTexture, format: THREE.RedFormat, type: THREE.UnsignedByteType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
}

/** What a view is about to change of the sun, kept; the function returned gives all of it back. */
export function keepSun(sun) {
  const { shadow } = sun, { camera } = shadow;
  const had = {
    cast: sun.castShadow, position: sun.position.clone(), target: sun.target.position.clone(), size: shadow.mapSize.clone(), box: [camera.left, camera.right, camera.top, camera.bottom, camera.near, camera.far],
    values: { bias: shadow.bias, normalBias: shadow.normalBias, radius: shadow.radius, intensity: shadow.intensity, autoUpdate: shadow.autoUpdate },
  };
  return () => {
    sun.castShadow = had.cast;
    sun.position.copy(had.position);
    sun.target.position.copy(had.target);
    Object.assign(shadow, had.values);
    [camera.left, camera.right, camera.top, camera.bottom, camera.near, camera.far] = had.box;
    camera.updateProjectionMatrix();
    if (!shadow.mapSize.equals(had.size)) {
      shadow.mapSize.copy(had.size);
      dropMap(shadow);
    }
  };
}
