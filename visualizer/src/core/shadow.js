// The sun's shadow fitted to what is looked at, for a view that stands still (the Machines shelves at High).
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

/** The shadow's picture let go: three.js makes one of the size now asked for when it next draws it. */
function dropMap(shadow) {
  shadow.map?.dispose();
  shadow.map = null;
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
