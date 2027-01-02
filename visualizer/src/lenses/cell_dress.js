// What a drawn cell wears, and how its builders ask for it: the zones, the parts and the scenery of the cell lens
// (src/lenses/cell.js), kept here so that whatever else draws a cell with the lens's builders (a body model of a
// replay, src/bodies/) dresses it as the Scope view does, from one copy of the code.
//
//   makeZone     a group of things that fade in and out together
//   Part         one drawn thing bound to one entity of the scene (or to none), with the materials it wears
//   neutralOf    a material of scenery, entered in its zone
//   cellContext  what the cell's builders are handed (cell_parts.js, `ctx`): parts, scenery, lines, dots, sprites
//   colourZone   the page's palette put on a zone
//   showZone     a zone's fade put on what it holds
//
// Whoever owns the zones is the `host`. What is read of it: `stage.numbers` (the look's shared numbers,
// core/materials.js), `colourBy` ("biology" or "status"), `dustFade`, and for the builders' context
// `capabilityByPart`, `absent`, `model`, `zones`, `sceneryLooks`, `bind(entity, zone, anchor, missing)` and
// `neutral(zone, material, options)`. The cell lens is its own host; nothing here knows which view it is drawn in.

import * as THREE from "../three.js";
import { statusToken } from "../core/theme.js";
import { glyphSprite, soften, enrich, jostle } from "../core/materials.js";
import { paintedTexture } from "../core/painted.js";
import { instanced } from "./parts/geometry.js";
import { jobsShow } from "./parts/proteins.js";

const WHITE = new THREE.Color(0xffffff), BLACK = new THREE.Color(0x000000);

let roundDot = null;
/** A soft round dot for point clouds, drawn once. */
export function dotTexture() {
  if (!roundDot) {
    roundDot = paintedTexture(32, 32, (context) => {
      context.fillStyle = "#ffffff";
      context.beginPath();
      context.arc(16, 16, 13, 0, Math.PI * 2);
      context.fill();
    });
  }
  return roundDot;
}

/** Of a dot's ink, its shape by how faint it is, the least that is drawn. The rest of its soft edge is cut. */
const CUT = 0.35;
/** The most of its shape that a dot `wide` of the picture's pixels wide has in any of them: one under four is read from the small sizes of its texture, where the round shape and the nothing beside it are mixed. */
const mostOf = (wide) => 1 - 0.48 * Math.min(1, Math.max(0, 2 - Math.log2(wide)));
/** So near the cut one card finds a dot and another does not: it counts as cut. */
const NEARLY = 1.01;

/**
 * Where a cloud of dots is cut, as faint as it is now, on a screen with so many of the picture's pixels to one of the page's. By its ink a faint cloud would be lost whole. So one that is known by name (`byShape`) is cut
 * by its shape alone, and every one keeps the pixels it has while it steps back (`back`, the share that leaves of it): it is fainter, not gone. Of what the cut still lets none through nothing is drawn, and nothing of
 * it goes about in a living cell (`isSeen`, cell_living.js); a press meets it as before.
 */
export function cutDots(material, ratio, back = 1) {
  const { opacity, size, userData: { byShape } } = material;
  material.alphaTest = Math.max(1e-4, CUT * (byShape ? opacity : back)); // never none at all: that is another shader
  material.visible = opacity * mostOf(size * ratio) > NEARLY * material.alphaTest;
}

/**
 * A group of things that fade in and out together. `scale` is micrometres per unit, for what is built in the cell's
 * frame; `cut` the height at which a part that asks to be clipped is cut open, in the zone's own units. `screen` is what
 * its dots are cut for (`cutDots`): the renderer. Without one, in the bodies of a replay, they are cut by their ink.
 */
export function makeZone(name, mode = null, scale = 1, cut = 0, screen = null) {
  const zone = { name, mode, screen, range: {}, root: new THREE.Group(), parts: [], neutrals: [], labels: [], fade: -1, cutPlanes: [new THREE.Plane(new THREE.Vector3(0, -1, 0), cut * scale)] };
  zone.root.scale.setScalar(scale);
  return zone;
}

/** One drawn thing bound to one entity of the scene. */
export class Part {
  constructor(lens, entity, zone, anchor) {
    this.lens = lens;
    this.entity = entity;
    this.zone = zone;
    this.anchor = anchor || null;
    this.status = entity?.status || null;
    this.materials = [];
    this.group = new THREE.Group();
    if (entity) this.group.userData.pick = entity.id;
    else this.group.userData.unpickable = true;
    // A planned part is drawn whole where colour shows the kind of part, and as a sketch where it
    // shows status (the user, 16 November 2026): see colour(). Picked through only as a sketch.
    this.group.userData.seeThrough = false;
    zone.root.add(this.group);
    zone.parts.push(this);
  }

  /** Whether this part is drawn as a sketch now: a planned part, where colour shows status. */
  get sketching() {
    return this.status === "planned" && this.lens.colourBy === "status";
  }

  add(...objects) {
    this.group.add(...objects);
  }

  /**
   * A material for this part. hue names its biology colour (used with "Colour: Biology");
   * shade lightens (+) or darkens (-). A planned part is drawn whole with "Colour: Biology"
   * and is a sketch with "Colour: Status": its material has a twin, a wire mesh, which takes
   * its place there (colour()). line or wire ask for a sketch in both. rim and alphaRim give solid parts a soft lit edge.
   * For the resting look (core/look.js): thin is how much light the part lets through,
   * texture a surface texture ("grain", "folds" with its long way as axis, "pores"),
   * shimmer marks a membrane, and drift is how far a crowd of copies jostles about.
   * contact: false keeps a solid part out of contact shade (a shell cut open, whose inside
   * would otherwise go dark like a pit).
   */
  material({ hue = null, opacity = 1, wire = false, line = false, shade = 0, emissive = 0, roughness = 0.42, flat = false, side = THREE.FrontSide, clip = false, depthWrite, rim = 0.3, alphaRim = 0, thin = 0, texture = null, axis = null, shimmer = false, drift = 0, contact = true } = {}) {
    const sketch = wire || line;
    let material;
    if (sketch) {
      material = new THREE.MeshBasicMaterial({ wireframe: !line, transparent: true, opacity: line ? 0.9 : 0.6, depthWrite: false });
      opacity = material.opacity;
    } else {
      material = new THREE.MeshStandardMaterial({ roughness, metalness: 0, flatShading: flat, side, transparent: opacity < 1, opacity, depthWrite: depthWrite ?? opacity === 1 });
      const numbers = this.lens.stage.numbers;
      if (thin || texture || shimmer) enrich(material, numbers, { rim, alphaRim, thin, texture, axis, shimmer, unit: this.zone.root.scale.x });
      else soften(material, { rim, alphaRim });
      if (drift) jostle(material, numbers, { reach: drift });
      if (!contact) material.userData.noContact = true;
    }
    if (clip) material.clippingPlanes = this.zone.cutPlanes;
    this.register(material, { base: opacity, full: opacity, hue, shade, emissive, sketch });
    if (!sketch && this.status === "planned") {
      // Its sketch, for "Colour: Status": a grey wire mesh, swapped in for it by colour().
      const twin = new THREE.MeshBasicMaterial({ wireframe: true, transparent: true, opacity: 0.6, depthWrite: false, side });
      if (clip) twin.clippingPlanes = this.zone.cutPlanes;
      this.register(twin, { base: 0.6, full: 0.6, hue: null, shade: 0, emissive: 0, sketch: true, twinOf: material });
      material.userData.twin = twin;
    }
    return material;
  }

  /** Dots, for what is too small to draw as shapes. size is in screen pixels. `byShape`: however faint, they are there (`cutDots`). */
  points({ hue = null, shade = 0, size = 1.6, opacity = 0.9, drift = 0, byShape = false } = {}) {
    const material = new THREE.PointsMaterial({ size, sizeAttenuation: false, map: dotTexture(), alphaTest: CUT, transparent: true, opacity, depthWrite: false });
    if (drift) jostle(material, this.lens.stage.numbers, { reach: drift });
    return this.register(material, { base: opacity, full: opacity, hue, shade, emissive: 0, sketch: false, dust: true, byShape });
  }

  /** Thin lines: fine structure of a part, or a sketch where no hue is given. */
  lineMaterial({ hue = null, opacity = 0.8 } = {}) {
    const material = new THREE.LineBasicMaterial({ transparent: true, opacity, depthWrite: false });
    return this.register(material, { base: opacity, full: opacity, hue, shade: 0, emissive: 0, sketch: !hue });
  }

  /**
   * Draws nothing, but can be clicked: the body of a part that is drawn only as outlines. A material that is not visible
   * leaves its mesh out of every frame, and a press's ray still meets the mesh.
   */
  proxyMaterial() {
    return (Part.proxy ??= new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false, visible: false }));
  }

  register(material, data) {
    material.userData = { ...material.userData, ...data, solidDepth: material.depthWrite };
    // Filmic light is for the natural colours of lit parts. A sketch's grey says "planned": it
    // stays as the legend shows it. And what gives off light of its own (the fuel's sparks, ions)
    // keeps the colour it has: rolled off, the fuel's yellow turned to the mitochondria's orange.
    material.toneMapped = !data.sketch && !(data.emissive > 0);
    this.materials.push(material);
    return material;
  }

  colour(palette) {
    const byBiology = this.lens.colourBy === "biology";
    // A planned part: whole, or its sketch. Each mesh wears the one of its two materials that fits.
    const sketching = this.sketching;
    this.group.userData.seeThrough = sketching;
    if (this.status === "planned") {
      this.group.traverse((object) => {
        const worn = object.material;
        if (sketching && worn?.userData?.twin) object.material = worn.userData.twin;
        else if (!sketching && worn?.userData?.twinOf) object.material = worn.userData.twinOf;
      });
    }
    for (const material of this.materials) {
      const data = material.userData;
      // Dots and lines of a planned part turn grey where it is a sketch; a designed part is faint where colour shows status.
      const sketch = data.sketch || (sketching && !data.twinOf && !data.twin);
      if (material.isPointsMaterial || material.isLineBasicMaterial) {
        const toneMapped = !sketch && !(data.emissive > 0);
        if (material.toneMapped !== toneMapped) {
          material.toneMapped = toneMapped;
          material.needsUpdate = true;
        }
      }
      data.base = data.full * (!byBiology && this.status === "designed" && !data.sketch ? 0.45 : 1);
      const name = sketch ? "ghost" : byBiology && data.hue ? data.hue : statusToken(this.status);
      const colour = new THREE.Color(palette[name] || palette.ghost);
      if (data.shade > 0) colour.lerp(WHITE, data.shade);
      else if (data.shade < 0) colour.lerp(BLACK, -data.shade);
      material.color.copy(colour);
      data.tint = colour;
      // The rim is a lighter tone of the part's own colour, so the colour still reads.
      data.rim?.uRimColor.value.copy(colour).lerp(WHITE, palette.dark ? 0.35 : 0.65);
    }
  }

  /** dim: another part is in focus. hot: this part is under the pointer or selected. */
  look(fade, dim, hot) {
    const back = dim ? 0.14 : 1, { screen } = this.zone;
    for (const material of this.materials) {
      const data = material.userData;
      const opacity = data.base * (data.share ?? 1) * fade * back * (data.dust ? this.lens.dustFade : 1); // `share`: how much of it is there, where it comes apart from its zone (sheet_parts.js)
      material.opacity = opacity;
      material.transparent = opacity < 0.999 || data.dust === true;
      if (material.isPointsMaterial && screen) cutDots(material, screen.getPixelRatio(), back);
      material.depthWrite = data.solidDepth && opacity > 0.9;
      if (material.emissive && data.tint) material.emissive.copy(data.tint).multiplyScalar(data.emissive + (hot ? 0.26 : 0));
    }
  }
}

/**
 * How bright the proteins' own colour is made in each light the cell is seen by (cell_levels.js), at the cell's stop and in the close-up, so
 * that what is drawn is the key's colour: light adds a little to a ball's lit side, the more the nearer one is, and in the light from
 * one side its fellows' shadows take more at the cell's stop. Read from the picture: a change of those lights asks for them anew.
 */
const LIFT = { plain: [0.84, 0.8], oneSided: [1.42, 0.95], gel: [0.84, 0.76] };
function liftOf(lens) {
  const { finery, stage, currentStops } = lens, [far, near] = LIFT[!finery?.row ? "plain" : finery.gel ? "gel" : "oneSided"];
  const [cell, close] = ["cell", "molecule"].map((id) => Math.log(lens.stopView(currentStops.find((stop) => stop.id === id)).distance));
  return near + (far - near) * THREE.MathUtils.clamp((Math.log(stage.rig.distance) - close) / (cell - close), 0, 1) ** 2;
}

/**
 * A cell's own proteins by kind (parts/proteins.js): no part of the map, so none has a status, and none is ever lit as one. Each
 * wears its job's colour while colour may say that (jobsShow), and one plain grey when it says anything else; they step back with
 * every other part when one is chosen. A press on one chooses what it stands in, `within`: the membrane, or the cell's inside.
 */
export class ProteinsPart extends Part {
  constructor(lens, zone, shapes, marks, within) {
    super(lens, null, zone, null);
    this.within = within;
    this.group.userData.unpickable = false;
    this.group.userData.pick = (hit) => within[hit.object.userData.marks[hit.object.userData.met]?.held ? "held" : "loose"] ?? null;
    this.worn = this.material({ roughness: 0.55, rim: 0.2 });
    this.meshes = shapes.map((shape, which) => {
      const own = marks.filter((mark) => mark.shape === which), mesh = instanced(shape, this.worn, own.map(({ position, turn, radius }) => ({ position, turn, scale: radius })));
      mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(own.length * 3).fill(1), 3);
      mesh.userData.marks = own;
      mesh.raycast = (raycaster, hits) => meetsBall(mesh, raycaster, hits);
      this.add(mesh);
      return mesh;
    });
  }

  colour(palette) {
    this.palette = palette;
    this.jobs = jobsShow(this.lens);
    const plain = new THREE.Color(palette.ghost).lerp(WHITE, palette.dark ? 0.1 : 0.32), tones = new Map();
    if (this.jobs) this.worn.color.setScalar(liftOf(this.lens));
    else this.worn.color.copy(plain);
    this.worn.userData.tint = this.worn.color.clone();
    this.worn.userData.rim?.uRimColor.value.copy(plain).lerp(WHITE, palette.dark ? 0.35 : 0.65);
    const toneOf = (token) => tones.get(token) || tones.set(token, new THREE.Color(palette[token.replace(/-(.)/g, (_, letter) => letter.toUpperCase())])).get(token);
    for (const mesh of this.meshes) {
      mesh.userData.marks.forEach(({ token }, index) => mesh.setColorAt(index, this.jobs ? toneOf(token) : WHITE));
      mesh.instanceColor.needsUpdate = true;
    }
  }

  /** Back with all else while a part, a status or a model group is chosen; what steps back throws no shadow (cell.js, refresh). */
  stepBack() {
    const { lens } = this;
    this.dim = Boolean(lens.isolate || lens.together || (lens.selected && lens.model.get(lens.selected)?.kind === "capability"));
    this.look(Math.max(0, this.zone.fade), this.dim, false);
  }

  /** Follow what the page shows now: whether colour says the jobs, and whether they are in the picture at all. Returns whether the key to them comes or goes. */
  follow() {
    if (!this.palette) return false;
    if (jobsShow(this.lens) !== this.jobs) this.colour(this.palette);
    else if (this.jobs) this.worn.userData.tint.copy(this.worn.color.setScalar(liftOf(this.lens)));
    this.seen = this.zone.fade > 0.05; // not from so far away that the cell has given way to its sheet
    const told = this.jobs && this.seen && !this.dim, changed = told !== this.told;
    this.told = told;
    return changed;
  }
}

/** The nearest of a mesh's balls that a ray meets, in place of three.js's own test of every triangle of every copy; which one is kept on the mesh. */
function meetsBall(mesh, raycaster, hits) {
  const ray = raycaster.ray.clone().applyMatrix4(mesh.matrixWorld.clone().invert()), ball = new THREE.Sphere(), at = new THREE.Vector3(), nearest = new THREE.Vector3();
  let best = Infinity;
  mesh.userData.met = null;
  mesh.userData.marks.forEach(({ position, radius }, index) => {
    ball.set(position, radius);
    if (!ray.intersectSphere(ball, at)) return;
    const far = at.distanceToSquared(ray.origin);
    if (far < best) (best = far), nearest.copy(at), (mesh.userData.met = index);
  });
  if (mesh.userData.met === null) return;
  const point = nearest.applyMatrix4(mesh.matrixWorld), distance = point.distanceTo(raycaster.ray.origin);
  if (distance >= raycaster.near && distance <= raycaster.far) hits.push({ distance, point, object: mesh, instanceId: mesh.userData.met });
}

/** A material of scenery, entered in its zone: neutral glass or the page's own ink, with no status. */
export function neutralOf(zone, material, { opacity = 0.5, colour = "ghost", natural = null } = {}) {
  // `natural` names the colour a piece of scenery has in life (a chloroplast's green). It wears it
  // where the cell is coloured by kind, and the neutral colour where colour shows status.
  material.userData = { ...material.userData, base: opacity, colour, natural };
  // Scenery in the page's own ink (outlines, marks) stays out of filmic light; glass takes it with the parts.
  material.toneMapped = material.isMeshStandardMaterial === true;
  material.opacity = opacity;
  zone.neutrals.push(material);
  return material;
}

/** What the cell's builders are handed for one zone (cell_parts.js, `ctx`): each call asks the host for a part, or draws scenery. */
export function cellContext(host, zone) {
  return {
    // A capability that has no place in the species shown is drawn, where its structure
    // is drawn at all, as scenery: nothing to click and no name.
    part: (name, anchor) => {
      const entity = host.capabilityByPart.get(name);
      return host.bind(entity && host.absent.has(entity.id) ? null : entity, zone, anchor, entity ? null : name);
    },
    scale: (id, anchor) => host.bind(host.model.get(id), zone, anchor, id),
    // The cell's proteins by kind (parts/proteins.js). A press on one chooses the part it stands in, where the cell has it.
    proteins: (shapes, marks) => {
      const idOf = (name) => { const id = host.capabilityByPart.get(name)?.id; return id && !host.absent.has(id) ? id : null; };
      return new ProteinsPart(host, zone, shapes, marks, { loose: idOf("cytoplasm"), held: idOf("membrane") });
    },
    // Whether the scene has a capability drawn at this part (a scene made before a part was added has none).
    known: (name) => host.capabilityByPart.has(name),
    neutral: (options = {}) => {
      const material = new THREE.MeshStandardMaterial({ roughness: 0.6, metalness: 0, transparent: true, side: options.side ?? THREE.FrontSide, depthWrite: options.depthWrite ?? false });
      // Scenery takes the resting look as parts do: light through what is thin, a texture where one is asked for.
      if (options.thin || options.texture) enrich(material, host.stage.numbers, { rim: 0.2, alphaRim: options.glass || 0, thin: options.thin || 0, texture: options.texture || null, unit: zone.root.scale.x });
      else if (options.glass) soften(material, { rim: 0.2, alphaRim: options.glass });
      if (options.drift) jostle(material, host.stage.numbers, { reach: options.drift });
      if (options.contact === false) material.userData.noContact = true; // solid scenery that stays out of contact shade
      if (options.clip) material.clippingPlanes = zone.cutPlanes;
      return host.neutral(zone, material, options);
    },
    neutralPoints: ({ size = 1.4, opacity = 0.6, drift = 0, byShape = false } = {}) => {
      const material = new THREE.PointsMaterial({ size, sizeAttenuation: false, map: dotTexture(), alphaTest: CUT, transparent: true, depthWrite: false });
      material.userData = { dust: true, byShape };
      if (drift) jostle(material, host.stage.numbers, { reach: drift });
      return host.neutral(zone, material, { opacity });
    },
    neutralLine: (options = {}) =>
      host.neutral(zone, options.dashed ? new THREE.LineDashedMaterial({ transparent: true, dashSize: options.dash ?? 3, gapSize: options.gap ?? 2.2 }) : new THREE.LineBasicMaterial({ transparent: true }), options),
    illustrate: (object, zoneName) => {
      object.userData.unpickable = true;
      (zoneName ? host.zones.find((item) => item.name === zoneName) : zone).root.add(object);
    },
    // Scenery that can be chosen (cell_scenery.js): no capability stands behind it, and the host describes it by this id.
    scenery: (object, id) => {
      object.userData.pick = id;
      if (!host.sceneryLooks.has(id)) host.sceneryLooks.set(id, new Set());
      object.traverse((item) => item.material && host.sceneryLooks.get(id).add(item.material));
      zone.root.add(object);
    },
    sprite: (part, text, position, size) => {
      const sprite = glyphSprite(text, "#ffffff", size);
      sprite.position.copy(position);
      sprite.userData.unpickable = true;
      sprite.material.toneMapped = false; // a mark, in the page's own ink
      host.neutral(part.zone, sprite.material, { opacity: 0.85, colour: "fg" });
      part.add(sprite);
    },
  };
}

/** The page's palette on a zone: each part by its kind or its status, each piece of scenery neutral, or in its natural colour where colour shows kind. */
export function colourZone(zone, palette, colourBy) {
  for (const part of zone.parts) part.colour(palette);
  for (const material of zone.neutrals) {
    const natural = colourBy === "biology" ? material.userData.natural : null;
    material.color.set(palette[natural || material.userData.colour] || palette.ghost);
    material.userData.rim?.uRimColor.value.copy(material.color).lerp(WHITE, 0.5);
  }
}

/** Whether a surface is solid while its zone is whole, and seen through while that fades (`Part.look`): scenery is always seen through. */
export const turns = ({ userData: { hue, base, dust } }) => hue !== undefined && base >= 0.999 && !dust;

/** A zone's fade on what it holds: its parts' look, and its scenery's opacity. `dustFade` is the host's, for what is drawn as dots, and `ink` for its lines (`inkOf`, cell_levels.js). */
export function showZone(zone, fade, dustFade = 1, ink = 1) {
  for (const part of zone.parts) part.look(fade, part.dim, part.hot);
  for (const material of zone.neutrals) {
    material.opacity = (material.isLineBasicMaterial ? Math.min(1, material.userData.base * ink) : material.userData.base) * fade * (material.userData.dust ? dustFade : 1);
    material.transparent = true;
    if (material.isPointsMaterial && zone.screen) cutDots(material, zone.screen.getPixelRatio());
  }
}
