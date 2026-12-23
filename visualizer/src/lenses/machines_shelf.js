// The organelles of the species shown, on a shelf of the Machines view (schema/MACHINE_CATALOGUE.md, "Organelles").
// Asked for on 20 November 2026: the organelles stand in the Machines view as the machines do, on a shelf above the
// bench, drawn with the 3D models the Cell view already has, at the bench's one scale.
//
// Each organelle is drawn by the Cell view's own builders, imported and called as they are (cell_parts.js, buildCell,
// with the part modules of the structures and the mitochondria; nothing of them is copied here): the cell's parts are
// built in the cell's own frame by a context of this view's, the organelle's part is lifted out of the cell, centred,
// and set at the size its species' file states. Which of the model's widths that size sets is said for each kind
// (MODELS): the nucleus's width, the reticulum's sheet, a Golgi cisterna's width, a mitochondrion's width and length.
// Every other proportion of the model is the Cell view's choice, and the panel says so. Nothing here names a species.

import * as THREE from "../three.js";
import { buildCell } from "./cell_parts.js";
import { CUT, STYLE } from "./cell_layout.js";
import { CISTERNAE } from "./cell_structures.js";
import structures from "./parts/structures.js";
import mitochondria from "./parts/mitochondria.js";
import scenery from "./parts/scenery.js";
import { UNIT_NM } from "./machines_layout.js";
import { seeded, tubes } from "./parts/geometry.js";

const UP = new THREE.Vector3(0, 1, 0);
const listed = (words) => (words.length > 1 ? `${words.slice(0, -1).join(", ")} and ${words.at(-1)}` : words[0]);

/**
 * For each organelle kind: the part of the Cell view that draws it, in which of the Cell view's two pictures ("real", to
 * scale; "schematic", parts enlarged), the measure its species' file sets, and the model's own measure of it, in the
 * cell's frame. `one` takes the first of the parts the builder makes (a mitochondrion of the three cut open at the surface).
 */
export const MODELS = {
  nucleus: { part: "nucleus", hue: "bioNucleus", mode: "real", sets: "across", model: () => 2 * STYLE.real.nucleusRadius, words: "the nucleus as the Cell view draws it to scale: its double envelope opened by a wedge, its pores as dots, its nucleolus and its chromatin" },
  "endoplasmic-reticulum": { part: "er", hue: "bioEr", mode: "real", sets: "thick", model: () => STYLE.real.er.thickness, lines: false, words: "the rough endoplasmic reticulum as the Cell view draws it to scale: sheets folded to and fro in two arms, without the tubules it draws through the cell" },
  "golgi-apparatus": { part: "golgi", hue: "bioGolgi", mode: "real", sets: "cisterna", model: () => Math.max(...CISTERNAE.real), words: `the Golgi apparatus as the Cell view draws it to scale in an animal cell: a ribbon of stacks, each of ${STYLE.real.golgi.count} curved cisternae, with vesicles budding from their rims` },
  // A plant cell's chloroplast: one of the lens-shaped bodies the Cell view's scenery builder lines the cell with (cell_scenery.js).
  chloroplast: { part: "scenery:chloroplasts", hue: "bioChloroplast", mode: "real", sets: "across", instance: true, words: "a chloroplast as the Cell view draws it in a plant cell: a lens-shaped body, a little flatter than it is wide" },
  mitochondrion: { part: "mitochondria", hue: "bioMito", mode: "schematic", sets: "capsule", one: true, words: "one mitochondrion as the Cell view draws those cut open at the cell's surface: its outer membrane opened from above, its matrix and the folds of its inner membrane" },
  // A centriole: one of the two barrels of the centrosome that the Cell view draws as scenery beside an animal cell's nucleus, built
  // with its structures (cell_structures.js) and handed to the context's scenery hook; the upright barrel, laid on its side.
  centriole: { part: "scenery:centrosome", hue: "edge", recolour: true, mode: "real", sets: "barrel", barrel: true, words: "one centriole as the Cell view draws each of the two in an animal cell's centrosome: a short barrel of nine rods, laid on its side" },
};
/** The Cell view's scenery that its structures' builder hands on (not the scenery part module): an animal cell's centrosome. */
const OF_STRUCTURES = new Set(["scenery:centrosome"]);

/**
 * The organelles the Cell view has no model of: a simple model of each, built here (an illustration), at one unit across, its
 * measure the whole's width (`across`), or the body's where it carries tubules. Asked for on 20 November 2026: the rest of the
 * organelles as 3D models, not flat cards. Each claims no structure beyond what its plain line and its source give; `choice` is
 * what the panel says is the picture's. `make`: `shell`, a sphere of `layers` membranes cut open over a darker lumen; `coat`, a
 * sphere studded with knobs for its coat; `tubules`, a sphere with short tubules; `spindle`, a body pointed at both ends; `ball`, a plain sphere.
 */
export const SIMPLE = {
  "plasmodial-nucleus": { make: "nucleus", hue: "bioNucleus", words: "a cutaway nucleus with a double envelope and nucleolus", choice: "pore placement, the opening and interior proportions are illustrative" },
  "tubular-mitochondrion": { make: "tubular-cristae", hue: "bioMito", words: "a cutaway ellipsoid with tubular cristae and a central nucleoid", choice: "the arrangement of the cristae is illustrative" },
  "extracellular-vesicle": { make: "shell", hue: "bioWater", words: "a cutaway extracellular vesicle", choice: "the membrane thickness and opening are illustrative" },
  "envelope-section": { make: "envelope", hue:"bioFuel", words:"a membrane patch beneath a raised S-layer lattice", choice:"the lateral extent and motif spacing are illustrative" },
  "cell-bridge": { make: "bridge", hue: "bioCell", words: "an open-ended bridge with an outer coat and inner membrane", choice: "the layer spacing and longitudinal cut are illustrative" },
  lysosome: { make: "shell", layers: 1, hue: "bioSignal", words: "a sphere of one membrane, cut open over its darker lumen", choice: "the membrane's thickness, the lumen's shade and where it is cut open are the picture's choice" },
  peroxisome: { make: "shell", layers: 1, hue: "bioFuel", words: "a sphere of one membrane, cut open over its darker lumen", choice: "the membrane's thickness, the lumen's shade and where it is cut open are the picture's choice" },
  autophagosome: { make: "shell", layers: 2, hue: "bioPump", words: (size) => `${size?.long_um ? "a body a little longer than it is wide" : "a sphere"}, of two membranes, cut open over its darker lumen`, choice: "its cargo is not drawn, and the membranes' thickness and the gap between them, the lumen's shade and where it is cut open are the picture's choice" },
  "copi-vesicle": { make: "coat", hue: "bioGolgi", words: "a small sphere of membrane studded with knobs that stand for its coat", choice: "the size above is the whole's, coat included, and how many knobs, how large and how thick the coat is are the picture's choice" },
  "clathrin-coated-vesicle": { make: "cage", hue: "bioGolgi", words: "a small sphere of membrane inside an open cage that stands for its clathrin coat", choice: () => "the cage's pattern and how wide its ribs are the picture's choice" },
  "endocytic-vesicle": { make: "tubules", hue: "bioWater", words: "a small sphere with short tubules, for the vesicles and tubules its source measured", choice: "the size above is the sphere's, and how many tubules, how long and how wide are the picture's choice" },
  rhabdite: { make: "spindle", hue: "bioSignal", words: "a slender body pointed at both ends", choice: "its width, how its ends taper and its shade are the picture's choice" },
  // Shapes made at the size itself (`atSize`: `drawn`, in the view's units), where one number does not set the whole: what a source
  // gives beside the first measure (a stack's height, how many cisternae, a helix's radius and pitch, each layer's thickness) is
  // drawn at it, and `choice` names as the picture's only what the source left out.
  "golgi-stack": { make: "stack", hue: "bioGolgi", words: "one separate stack of dished cisternae, with vesicles by their rims, not the ribbon of joined stacks of a vertebrate's cell", choice: (size) => `${[size?.cisternae ? null : "how many cisternae", size?.tall_um ? null : "how tall the stack is"].filter(Boolean).map((words) => `${words}, `).join("")}how wide each other cisterna is, how they curve, and the vesicles are the picture's choice` },
  "tubular-reticulum": { make: "net", hue: "bioEr", words: "a patch of the reticulum's network of tubules, joined three at a time", choice: () => "how large the patch is, how far apart its tubules lie and how they bend are the picture's choice" },
  "reticulum-sheets": { make: "sheets", hue: "bioEr", words: "a few sheets of the reticulum side by side, each folded gently along its length", choice: () => "how many sheets there are, how long and tall they are, how far apart they stand and how they fold are the picture's choice" },
  filament: { make: "helix", hue: "bioSignal", words: "one filament as a helix", choice: (size) => `${listed([size?.pitch_um ? null : "its helix, which the source does not measure", size?.hand ? null : "which way it winds", "where its ends lie"].filter(Boolean))} ${size?.pitch_um && size.hand ? "is" : "are"} the picture's choice` },
  "layered-envelope": { make: "layers", hue: "bioMembrane", words: (size) => (size?.layers?.length === 1 ? "a patch of the membrane, bent a little, its two faces and the core between them each cut back from the one below" : "a patch of the cell's envelope, bent a little, each layer set back from the one below it"), choice: (size) => (size?.layers?.length === 1 ? "how wide the patch is, how it bends, how it is cut back and the look of its faces and core are the picture's choice" : "how wide the patch is, how it bends, how its layers are set back and the look of each are the picture's choice") },
  nucleoid: { make: "thread", hue: "bioNucleus", words: "a thread wound through a see-through body that marks how far it reaches", choice: () => "the thread's course, its width and its length are the picture's choice, and it is far shorter than the DNA" },
  vacuole: { make: "sac", hue: "bioWater", words: "a sac of one membrane, cut open", choice: () => "its rounded outline, its membrane's thickness and where it is cut open are the picture's choice" },
  "lipid-droplet": { make: "ball", hue: "bioFuel", shade: 0.35, words: "a plain sphere", choice: "its surface and shade are the picture's choice" },
};

/** The size an organelle is drawn at, in the view's units (one is ten nanometres), from its catalogue entry's size; null where none is in hand. */
export function drawnSize(size) {
  if (!size) return null;
  const middle = (values) => (values.length > 1 ? (values[0] + values[values.length - 1]) / 2 : values[0]);
  const um = (values) => (middle(values) * 1000) / UNIT_NM;
  if (size.shape === "sphere" || size.shape === "lens") return { across: um(size.across_um), ...(size.coat_nm ? { coat: middle(size.coat_nm) / UNIT_NM, inside: middle(size.inside_nm) / UNIT_NM } : {}) };
  if (size.shape === "stack") return { cisterna: um(size.across_um), ...(size.tall_um ? { tall: um(size.tall_um) } : {}), ...(size.cisternae ? { cisternae: Math.round(middle(size.cisternae)) } : {}) };
  if (size.shape === "tubule") return { tube: middle(size.thick_nm) / UNIT_NM };
  if (size.shape === "helix") return { tube: middle(size.thick_nm) / UNIT_NM, long: um(size.long_um), ...(size.pitch_um ? { radius: um(size.radius_um), pitch: um(size.pitch_um) } : {}), ...(size.hand ? { hand: size.hand } : {}) };
  if (size.shape === "layers") return { layers: size.layers.map(({ kind, thick_nm }) => ({ kind, thick: middle(thick_nm) / UNIT_NM })) };
  if (size.shape === "sheet") return { thick: middle(size.thick_nm) / UNIT_NM };
  if (size.shape === "capsule") return { across: um(size.across_um), long: um(size.long_um) };
  return null;
}

/**
 * A context for the Cell view's builders (as cell.js gives its parts, in the few calls they make): each part's objects
 * kept by its name, its materials with the hue and shade they ask for (coloured from the page's palette in `paint`), a
 * material that asks to be cut by the cell's cut keeping the cut's plane to be set where the organelle stands. The look's
 * own effects (a rim, a texture, a jostle) are the Cell view's resting look and are not drawn here.
 */
function contextFor(known) {
  const parts = new Map(), materials = [];
  const keep = (material, look) => {
    material.userData = { ...material.userData, look };
    materials.push(material);
    return material;
  };
  let proxy = null;
  const part = (name, anchor) => {
    const made = { name, anchor: anchor ? anchor.clone() : new THREE.Vector3(), objects: [], priority: 0 };
    made.material = ({ hue = null, opacity = 1, shade = 0, roughness = 0.42, side = THREE.FrontSide, clip = false, depthWrite, flat = false } = {}) =>
      keep(new THREE.MeshStandardMaterial({ roughness, metalness: 0, flatShading: flat, side, transparent: opacity < 1, opacity, depthWrite: depthWrite ?? opacity === 1 }), { hue, shade, clip });
    made.points = ({ hue = null, shade = 0, size = 1.6, opacity = 0.9 } = {}) => keep(new THREE.PointsMaterial({ size, sizeAttenuation: false, transparent: true, opacity, depthWrite: false }), { hue, shade });
    made.lineMaterial = ({ hue = null, opacity = 0.8 } = {}) => keep(new THREE.LineBasicMaterial({ transparent: true, opacity, depthWrite: false }), { hue, shade: 0 });
    made.proxyMaterial = () => (proxy ??= new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false, visible: false })); // left out of every frame, met by a press (cell_dress.js)
    made.add = (...objects) => made.objects.push(...objects);
    if (!parts.has(name)) parts.set(name, []);
    parts.get(name).push(made);
    return made;
  };
  // Scenery wears its colour in life where it has one (a chloroplast's green), else the page's neutral; what can be chosen is kept by its id.
  const neutral = ({ opacity = 0.5, colour = "ghost", natural = null, side = THREE.FrontSide, depthWrite } = {}) => keep(new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0, side, transparent: opacity < 1, opacity, depthWrite: depthWrite ?? opacity === 1 }), { hue: natural || colour, shade: 0 });
  const scenery = (object, id) => {
    if (!known.includes(id)) return;
    if (!parts.has(id)) parts.set(id, []);
    parts.get(id).push({ name: id, objects: [object] });
  };
  const ctx = { part, scale: part, known: (name) => known.includes(name), neutral, neutralPoints: () => new THREE.PointsMaterial(), neutralLine: () => new THREE.LineBasicMaterial(), illustrate: () => {}, scenery, sprite: () => {} };
  return { ctx, parts, materials };
}

/**
 * The Cell view's models of a species' organelles, each lifted out of the cell it is built in: { kind -> { root, box,
 * model, planes, materials } }, in the cell's frame (`root` holds the part's objects where the cell put them; `box` is
 * their extent; `model` the Cell view's own measure the size sets; `planes` the clipping planes its materials share).
 * `cell` is what buildCell takes of the species (its shape and parts); `kinds` the organelle kinds wanted.
 */
export function organelleModels(cell, kinds, { whole = true } = {}) {
  const out = new Map();
  const byMode = new Map();
  for (const kind of kinds) {
    const model = MODELS[kind];
    if (!model) continue;
    if (!byMode.has(model.mode)) byMode.set(model.mode, []);
    byMode.get(model.mode).push(kind);
  }
  for (const [mode, wanted] of byMode) {
    const names = wanted.map((kind) => MODELS[kind].part);
    const own = contextFor(names), ignored = contextFor([]);
    // The structures (nucleus, ER, Golgi) from their own stream of chance; the mitochondria from the layout's, as the Cell view's
    // builder calls them, so that each model is the one its own builder draws.
    const ofScenery = (name) => name.startsWith("scenery:") && !OF_STRUCTURES.has(name); // drawn by the scenery part module
    const modules = [...(names.some((name) => name !== "mitochondria" && !ofScenery(name)) ? [structures] : []), ...(names.includes("mitochondria") ? [mitochondria] : []), ...(names.some(ofScenery) ? [scenery] : [])];
    const handles = buildCell(own.ctx, ignored.ctx, mode, cell, modules);
    const u = handles.frame.u;
    for (const kind of wanted) {
      const spec = MODELS[kind];
      const made = own.parts.get(spec.part) || [];
      let objects = made.flatMap((part) => part.objects);
      if (spec.one) {
        objects = objects.filter((object) => object.isGroup).slice(0, 1);
        // Lying along the shelf (its long axis along x), as the Cell view builds it before it turns it in the cell; its height kept, for the cut.
        for (const object of objects) object.rotation.set(0, 0, 0);
      }
      if (spec.instance) {
        // One of many: the first copy of an instanced shape, at its own size, lying as it was built (its flat axis upright).
        const many = objects.find((object) => object.isInstancedMesh);
        if (!many) continue;
        const matrix = new THREE.Matrix4(), place = new THREE.Vector3(), turn = new THREE.Quaternion(), size = new THREE.Vector3();
        many.getMatrixAt(0, matrix);
        matrix.decompose(place, turn, size);
        const one = new THREE.Mesh(many.geometry, many.material);
        one.scale.copy(size);
        objects = [one];
      }
      if (spec.barrel) {
        // One centriole: the rods of the centrosome's upright barrel (each rod's own axis upright; the other barrel lies across it),
        // told apart by their direction, not by the order they were made in; the cloud round both is left out. Laid on its side.
        const rods = objects.flatMap((object) => (object.isInstancedMesh ? [object] : object.children.filter((child) => child.isInstancedMesh)))[0];
        if (!rods) continue;
        const matrix = new THREE.Matrix4(), axis = new THREE.Vector3(), upright = [];
        for (let index = 0; index < rods.count; index++) {
          rods.getMatrixAt(index, matrix);
          if (axis.setFromMatrixColumn(matrix, 1).normalize().y > 0.9) upright.push(matrix.clone());
        }
        if (!upright.length) continue;
        const one = new THREE.InstancedMesh(rods.geometry, rods.material, upright.length);
        upright.forEach((value, index) => one.setMatrixAt(index, value));
        one.computeBoundingSphere();
        if (spec.recolour && rods.material.userData?.look) rods.material.userData.look = { ...rods.material.userData.look, hue: spec.hue };
        const lying = new THREE.Group();
        lying.rotation.z = -Math.PI / 2;
        lying.add(one);
        objects = [lying];
      }
      if (spec.lines === false) objects = objects.filter((object) => !object.isLine && !object.isLineSegments && !object.isPoints);
      if (!objects.length) continue;
      const root = new THREE.Group();
      for (const object of objects) root.add(object);
      // Picked as the organelle (its holder carries the id): the Cell view's own filters of a press are for its wedge in the cell.
      root.traverse((object) => {
        delete object.userData.pickFilter;
        delete object.userData.pick;
      });
      const box = boxOf(root), body = spec.model || spec.sets !== "capsule" ? null : capsuleOf(root);
      lighten(root, whole);
      const materials = materialsOf(root);
      // The planes its materials are cut by: the nucleus's wedge (made in the cell's world, its frame times u), and the cell's cut
      // for a part that asks for it (in the frame), each made once and moved with the organelle (placeModel).
      const planes = [];
      const cut = new THREE.Plane(new THREE.Vector3(0, -1, 0), CUT);
      let cutUsed = false;
      for (const material of materials) {
        if (material.userData?.look?.clip) {
          material.clippingPlanes = [cut];
          cutUsed = true;
        } else for (const plane of material.clippingPlanes || []) if (!planes.some((entry) => entry.plane === plane)) planes.push({ plane, scale: 1 / u });
      }
      if (cutUsed) planes.push({ plane: cut, scale: 1 });
      // The model's own measure: given by its builder's constants, or, for a mitochondrion, its body's width and length as built,
      // or, for a centriole's barrel, its length (along x, as it lies) and its width as built.
      const measure = spec.model ? { [spec.sets]: spec.model() } : spec.sets === "across" ? { across: Math.max(box.max.x - box.min.x, box.max.z - box.min.z) } : spec.barrel ? { long: box.max.x - box.min.x, across: Math.max(box.max.y - box.min.y, box.max.z - box.min.z) } : body;
      out.set(kind, { kind, root, box, measure, planes, materials: [...materials], words: spec.words, mode });
    }
  }
  return out;
}

/** There to be pressed and never drawn (a thread or a net is thinner than a fingertip at the shelf's stop): `costOf` leaves it out. */
const pressed = (geometry) => new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false, side: THREE.DoubleSide, visible: false }));

/** The makes of SIMPLE built at the size itself: each adds its meshes to `root`, in the view's units, standing on y = 0 or above it. */
const AT_SIZE = {
  // One Golgi stack, lying: each cisterna a dished disc with a swollen rim, the widest `cisterna` across and the whole `tall`.
  stack({ root, material, drawn }) {
    const count = drawn.cisternae || 5, tall = drawn.tall || 0.3 * drawn.cisterna, step = tall / (count - 1 + 0.55 + 0.9), thick = 0.55 * step, bow = 0.9 * step;
    const tops = [];
    for (let level = 0; level < count; level++) {
      // The widest in the middle of the stack, the others a little narrower toward both faces.
      const share = count > 1 ? Math.abs(level - Math.floor(count / 2)) / Math.max(1, Math.floor(count / 2)) : 0, radius = (drawn.cisterna / 2) * (1 - 0.16 * share);
      const rim = Math.min(0.62 * thick, 0.2 * radius), inner = radius - rim, at = (r) => bow * (r / (drawn.cisterna / 2)) ** 2;
      const profile = [new THREE.Vector2(0.0001, -0.3 * thick)];
      for (const r of [0.35, 0.7, 1]) profile.push(new THREE.Vector2(r * inner, at(r * inner) - 0.3 * thick));
      for (let turn = -2; turn <= 2; turn++) profile.push(new THREE.Vector2(inner + rim * Math.cos((turn * Math.PI) / 5), at(radius) + 0.5 * thick * Math.sin((turn * Math.PI) / 4)));
      for (const r of [1, 0.7, 0.35]) profile.push(new THREE.Vector2(r * inner, at(r * inner) + 0.3 * thick));
      profile.push(new THREE.Vector2(0.0001, 0.3 * thick));
      const disc = new THREE.Mesh(new THREE.LatheGeometry(profile, 36), material(0.22 - (0.5 * level) / Math.max(1, count - 1), { side: THREE.DoubleSide }));
      disc.position.y = level * step + 0.5 * thick;
      root.add(disc);
      tops.push({ y: disc.position.y + at(radius), radius });
    }
    // The stack is just as tall as its size says, from its lowest membrane to its highest.
    const { min, max } = boxOf(root), fit = tall / (max.y - min.y);
    root.children.forEach((disc) => {
      disc.scale.y = fit;
      disc.position.y = (disc.position.y - min.y) * fit;
    });
    for (const top of tops) top.y = (top.y - min.y) * fit;
    const random = seeded(4127), bud = Math.min(3, 0.5 * step + 1), stamp = new THREE.Object3D(), many = 3 * count;
    const buds = new THREE.InstancedMesh(new THREE.SphereGeometry(bud, 10, 8), material(0.12), many);
    for (let index = 0; index < many; index++) {
      const { y, radius } = tops[index % count], turn = 2.39996 * index + 0.4 * random();
      stamp.position.set(Math.cos(turn) * (radius + bud * (1.1 + 0.5 * random())), Math.max(bud, y), Math.sin(turn) * (radius + bud * (1.1 + 0.5 * random())));
      stamp.updateMatrix();
      buds.setMatrixAt(index, stamp.matrix);
    }
    buds.computeBoundingSphere();
    root.add(buds);
  },
  // A patch of the tubular network: tubes `tube` across along the edges of a shaken honeycomb, so that three meet at each joint.
  net({ root, material, drawn }) {
    const random = seeded(2203), cell = 34, tube = drawn.tube, nodes = new Map(), edges = [];
    const node = (x, z) => {
      const key = `${Math.round(x)}|${Math.round(z)}`;
      if (!nodes.has(key)) nodes.set(key, new THREE.Vector3(x + (random() - 0.5) * 0.55 * cell, 0.5 * tube + 1 + random() * 0.35 * cell, z + (random() - 0.5) * 0.55 * cell));
      return key;
    };
    const wide = Math.sqrt(3) * cell;
    for (let row = -2; row <= 2; row++) for (let column = -2; column <= 2; column++) {
      const x = (column + (row % 2 ? 0.5 : 0)) * wide, z = row * 1.5 * cell;
      const ring = Array.from({ length: 6 }, (_, corner) => node(x + cell * Math.sin((corner * Math.PI) / 3), z + cell * Math.cos((corner * Math.PI) / 3)));
      ring.forEach((from, corner) => {
        const pair = [from, ring[(corner + 1) % 6]].sort().join(">");
        if (!edges.includes(pair)) edges.push(pair);
      });
    }
    const list = edges.map((pair) => {
      const [a, b] = pair.split(">").map((key) => nodes.get(key)), middle = a.clone().lerp(b, 0.5).add(new THREE.Vector3((random() - 0.5) * 9, (random() - 0.5) * 5, (random() - 0.5) * 9));
      middle.y = Math.max(middle.y, 0.5 * tube);
      return { path: new THREE.CatmullRomCurve3([a, middle, b]), segments: 4, radius: tube / 2 };
    });
    root.add(new THREE.Mesh(tubes(list, 7), material(0)));
    const joints = new THREE.InstancedMesh(new THREE.SphereGeometry(0.62 * tube, 7, 5), material(0.05), nodes.size), stamp = new THREE.Object3D();
    [...nodes.values()].forEach((at, index) => {
      stamp.position.copy(at);
      stamp.updateMatrix();
      joints.setMatrixAt(index, stamp.matrix);
    });
    joints.computeBoundingSphere();
    root.add(joints);
    const box = boxOf(root), size = box.getSize(new THREE.Vector3()), plate = pressed(new THREE.BoxGeometry(size.x, size.y, size.z));
    plate.position.copy(box.getCenter(new THREE.Vector3()));
    root.add(plate);
  },
  // A few sheets of the reticulum on edge, side by side, each `thick` through with rounded corners, folded in step along its length.
  sheets({ root, material, drawn }) {
    const { thick } = drawn, many = 5, apart = 3.4 * thick, long = 28 * thick, tall = 11 * thick;
    for (let sheet = 0; sheet < many; sheet++) {
      const wide = long * (1 - 0.07 * Math.abs(sheet - 2)), high = tall * (1 - 0.1 * ((sheet * 2) % 3)), slab = new THREE.BoxGeometry(wide, high, thick, 30, 8, 1), at = slab.getAttribute("position");
      for (let index = 0; index < at.count; index++) {
        const x = at.getX(index), y = at.getY(index), u = (2 * x) / wide, v = (2 * y) / high;
        // The corners drawn in, so that a sheet's outline is a rounded one; then the fold, the same for each sheet at one place.
        const roundX = x * (1 - 0.1 * v ** 4), roundY = y * (1 - 0.34 * u ** 6);
        at.setXYZ(index, roundX, roundY + tall / 2, at.getZ(index) + (sheet - (many - 1) / 2) * apart + 1.5 * thick * Math.sin((roundX * 2 * Math.PI) / (17 * thick)));
      }
      slab.computeVertexNormals();
      root.add(new THREE.Mesh(slab, material(0.12 - 0.06 * sheet)));
    }
    const { min } = boxOf(root);
    for (const mesh of root.children) mesh.position.y = -min.y;
  },
  // A filament lying along the shelf: a helix of its own radius and pitch, or a slight wave where its source gives none, wound
  // the way its source says (`hand`), else to the right.
  helix({ root, material, drawn }) {
    const { tube, long } = drawn, radius = drawn.radius ?? 0.02 * long, pitch = drawn.pitch ?? long / 3, turns = long / pitch;
    const steps = Math.max(24, Math.ceil(turns * 16));
    const points = Array.from({ length: steps + 1 }, (_, index) => {
      const t = index / steps, angle = 2 * Math.PI * turns * t;
      return new THREE.Vector3((t - 0.5) * long, radius + tube / 2 + radius * Math.cos(angle), (drawn.hand === "left" ? -1 : 1) * radius * Math.sin(angle));
    });
    root.add(new THREE.Mesh(tubes([{ path: new THREE.CatmullRomCurve3(points), segments: Math.min(360, steps * 3), radius: tube / 2 }], 8), material(0, { side: THREE.DoubleSide })));
    const reach = Math.max(radius + tube / 2, 0.018 * long), body = pressed(new THREE.CylinderGeometry(reach, reach, long, 10).rotateZ(Math.PI / 2));
    body.position.y = radius + tube / 2;
    root.add(body);
  },
  // An envelope's patch: its layers from the cytoplasm's side up, each at its thickness, each a step back from the front of the
  // one below, all bent a little about the cell within. A membrane is its two faces and a paler core between them, each cut back
  // a little from the one below; a wall is a mesh of crossing strands within its thickness; a gap between layers a pale filling.
  layers({ root, material, drawn }) {
    const wide = 30, deep = 18, bow = 60, step = 1.1, solid = drawn.layers.filter(({ kind }) => kind !== "gap").length;
    let y = 0, back = 0, seen = 0;
    // A slab from `front` to the patch's back edge, its flat measures laid along the bend: as thick there as it is flat.
    const slab = (w, thick, d, made, { x = 0, low = y, z = 0, across = 12 } = {}) => {
      const geometry = new THREE.BoxGeometry(w, thick, d, across, 1, 1).translate(x, low + thick / 2, z), at = geometry.getAttribute("position");
      for (let index = 0; index < at.count; index++) {
        const angle = at.getX(index) / bow, out = bow + at.getY(index);
        at.setXYZ(index, out * Math.sin(angle), out * Math.cos(angle) - bow * Math.cos(wide / 2 / bow), at.getZ(index));
      }
      geometry.computeVertexNormals();
      root.add(new THREE.Mesh(geometry, made));
    };
    const sheet = (thick, front, made, low = y) => slab(wide, thick, deep - front, made, { low, z: -front / 2 });
    for (const { kind, thick } of drawn.layers) {
      if (kind === "gap") {
        const pale = material(0.45, { hue: "bioWater" });
        Object.assign(pale, { transparent: true, opacity: 0.28, depthWrite: false });
        sheet(thick, back + 3 * step, pale);
      } else {
        back = (seen * 0.4 * deep) / Math.max(1, solid - 1);
        if (kind === "wall") {
          const strand = 0.3 * thick, cord = material(0.1, { hue: "bioCyto" });
          for (let x = -wide / 2 + strand; x < wide / 2; x += 1.2) slab(strand, 0.6 * thick, deep - back, cord, { x, z: -back / 2, across: 1 });
          for (let z = -deep / 2 + strand; z < deep / 2 - back; z += 1.2) slab(wide, 0.6 * thick, strand, cord, { low: y + 0.4 * thick, z });
        } else {
          const shade = seen ? -0.12 : 0;
          sheet(0.3 * thick, back, material(shade));
          sheet(0.4 * thick, back + step, material(shade + 0.5), y + 0.3 * thick);
          sheet(0.3 * thick, back + 2 * step, material(shade), y + 0.7 * thick);
        }
        seen += 1;
      }
      y += thick;
    }
  },
  // A nucleoid: one thread wound through an ellipsoid `long` by `across`, whose see-through skin marks how far it reaches.
  thread({ root, material, drawn }) {
    const random = seeded(8161), { across } = drawn, long = drawn.long ?? across, stretch = long / across, reach = 0.46 * across, points = [];
    const at = new THREE.Vector3(0, 0, 0), way = new THREE.Vector3(1, 0, 0);
    for (let step = 0; step < Math.round(150 * Math.sqrt(stretch)); step++) {
      way.add(new THREE.Vector3(random() - 0.5, random() - 0.5, random() - 0.5).multiplyScalar(1.7)).normalize();
      const next = at.clone().addScaledVector(way, 0.2 * across), inside = Math.hypot(next.x / stretch, next.y, next.z);
      if (inside > reach) {
        way.set(-next.x / stretch, -next.y, -next.z).normalize();
        next.copy(at).addScaledVector(way, 0.2 * across);
      }
      points.push(next.clone().setY(next.y + across / 2));
      at.copy(next);
    }
    const path = new THREE.CatmullRomCurve3(points, true);
    root.add(new THREE.Mesh(tubes([{ path, segments: points.length * 3, radius: 0.016 * across }], 5, true), material(-0.1)));
    const skin = material(0.35);
    Object.assign(skin, { transparent: true, opacity: 0.2, depthWrite: false });
    const body = new THREE.Mesh(new THREE.SphereGeometry(across / 2, 36, 24).scale(stretch, 1, 1), skin);
    body.position.y = across / 2;
    root.add(body);
  },
  // A sac of one thin membrane, `across` wide and deep and `long` tall where its source gives a height, cut open toward the front.
  sac({ root, material, drawn }) {
    const { across } = drawn, tall = drawn.long ?? across, wedge = 1.7, start = Math.PI / 2 + wedge / 2 + 0.25, turn = 2 * Math.PI - wedge;
    for (const [radius, shade] of [[across / 2, 0.02], [0.985 * (across / 2), 0.3]]) {
      const wall = new THREE.Mesh(new THREE.SphereGeometry(radius, 48, 30, start, turn).scale(1, tall / across, 1), material(shade, { side: THREE.DoubleSide }));
      wall.position.y = tall / 2;
      root.add(wall);
    }
  },
  // A coated vesicle: the vesicle at its own width, and round it a cage of ribs as deep as the coat is thick, along the edges of a
  // football's twelve five-sided and twenty six-sided faces.
  cage({ root, material, drawn }) {
    const { across, coat = 0.2 * across, inside = 0.5 * across } = drawn, g = (1 + Math.sqrt(5)) / 2, middle = (across - coat) / 2;
    const vesicle = new THREE.Mesh(new THREE.SphereGeometry(inside / 2, 28, 20), material(0.25));
    const corners = [];
    for (const [a, b, c] of [[0, 1, 3 * g], [1, 2 + g, 2 * g], [g, 2, 2 * g + 1]]) for (const s of a ? [1, -1] : [1]) for (const t of [1, -1]) for (const u of [1, -1]) {
      const at = [a * s, b * t, c * u];
      for (let turn = 0; turn < 3; turn++) corners.push(new THREE.Vector3(at[turn], at[(turn + 1) % 3], at[(turn + 2) % 3]));
    }
    const edges = corners.flatMap((one, index) => corners.slice(index + 1).filter((other) => one.distanceTo(other) < 2.01).map((other) => [one.clone().setLength(middle), other.clone().setLength(middle)]));
    const ribs = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), material(-0.1), edges.length), turn = new THREE.Matrix4();
    edges.forEach(([from, to], index) => {
      const along = to.clone().sub(from), long = along.length(), out = from.clone().add(to).normalize(), side = new THREE.Vector3().crossVectors(along.normalize(), out);
      turn.makeBasis(along.multiplyScalar(long * 1.12), out.clone().multiplyScalar(coat), side.multiplyScalar(0.055 * across)).setPosition(out.multiplyScalar(middle));
      ribs.setMatrixAt(index, turn);
    });
    ribs.computeBoundingSphere();
    for (const mesh of [vesicle, ribs]) {
      mesh.position.y = across / 2;
      root.add(mesh);
    }
  },
};

/**
 * A simple model of an organelle the Cell view has no model of (SIMPLE), at one unit across, in the shape `placeModel` and
 * `paintModel` take: { kind, root, box, measure, planes, materials, words }. A kind with no entry there stands as a plain
 * sphere, or a capsule where its size gives a length. Every material carries its hue and shade (`look`), so a change of
 * theme repaints it. Its cut is made in the geometry (a sphere with a wedge left out toward the camera), not by clipping.
 */
export function simpleModel(kind, { long = 1, drawn = null } = {}) {
  const spec = SIMPLE[kind] || { make: long > 1 ? "capsule" : "ball", hue: "ghost", words: long > 1 ? "a plain capsule" : "a plain sphere", choice: "" };
  const materials = [];
  const material = (shade = 0, { side = THREE.FrontSide, roughness = 0.42, hue = spec.hue } = {}) => {
    const made = new THREE.MeshStandardMaterial({ roughness, metalness: 0.03, side });
    made.userData.look = { hue, shade: (spec.shade || 0) + shade };
    materials.push(made);
    return made;
  };
  const root = new THREE.Group();
  // The wedge left out of a shell faces the bench's camera (toward +z, a little to one side, as the nucleus's is opened).
  const wedge = 1.9, open = { start: Math.PI / 2 + wedge / 2 + 0.25, length: Math.PI * 2 - wedge };
  const shell = (radius, shade) => new THREE.Mesh(new THREE.SphereGeometry(radius, 36, 20, open.start, open.length), material(shade, { side: THREE.DoubleSide }));
  if (AT_SIZE[spec.make]) {
    if (!drawn) return null;
    AT_SIZE[spec.make]({ root, material, drawn });
    lighten(root);
    return { kind, root, box: boxOf(root), measure: { ...drawn }, atSize: true, planes: [], materials: [...materialsOf(root)], words: spec.words, choice: spec.choice, simple: true };
  }
  if (spec.make === "envelope") {
    const membrane=new THREE.Mesh(new THREE.BoxGeometry(3.4,.09,2.12),material(.04,{hue:"bioCell"}));
    membrane.position.y=-.045;
    root.add(membrane);
    const motif=new THREE.TorusGeometry(.29,.07,8,6);
    const coat=new THREE.InstancedMesh(motif,material(.12),20), stamp=new THREE.Object3D();
    stamp.rotation.x=Math.PI/2;
    for (let row=0; row<4; row++) for (let col=0; col<5; col++) {
      stamp.position.set((col-2)*.57+(row%2-.5)*.28,1,(row-1.5)*.49);
      stamp.updateMatrix();
      coat.setMatrixAt(row*5+col,stamp.matrix);
    }
    root.add(coat);
  } else if (spec.make === "bridge") {
    for (const [radius, opening, hue] of [[.49, 1.85, "bioFuel"], [.41, 1.23, "bioCell"]]) {
      const tube = new THREE.CylinderGeometry(radius,radius,long,48,1,true,opening/2,2*Math.PI-opening);
      root.add(new THREE.Mesh(tube.rotateZ(Math.PI/2),material(-.1,{side:THREE.DoubleSide,hue})));
    }
    // An oblique cut exposes the inner layer. A repeated relief distinguishes
    // the S-layer from the membrane even at the same magnification.
    const columns=Math.max(1,Math.floor(long/.20)), rows=12, stamp=new THREE.Object3D();
    const ridges=new THREE.InstancedMesh(new THREE.TorusGeometry(.077,.014,4,6),
      material(.09,{hue:"bioFuel"}),columns*rows);
    for (let col=0;col<columns;col++) for (let row=0;row<rows;row++) {
      const angle=1.02+(row+.5*(col%2))*(2*Math.PI-2.04)/rows;
      const normal=new THREE.Vector3(0,Math.sin(angle),Math.cos(angle));
      stamp.position.copy(normal).multiplyScalar(.495);
      stamp.position.x=long*((col+.5)/columns-.5);
      stamp.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1),normal);
      stamp.updateMatrix();
      ridges.setMatrixAt(col*rows+row,stamp.matrix);
    }
    root.add(ridges);
  } else if (spec.make === "nucleus" || spec.make === "tubular-cristae") {
    root.add(shell(.5,.12),shell(.46,-.22));
    const nucleus = spec.make === "nucleus";
    if (nucleus) {
      const random=seeded(5791), stamp=new THREE.Object3D();
      const pores=new THREE.InstancedMesh(new THREE.TorusGeometry(.022,.005,5,9),material(-.27),100);
      for (let i=0; i<pores.count; i++) {
        const a=open.start+random()*open.length, y=2*random()-1, r=Math.sqrt(1-y*y);
        const normal=new THREE.Vector3(-r*Math.cos(a),y,r*Math.sin(a));
        stamp.position.copy(normal).multiplyScalar(.5);
        stamp.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1),normal);
        stamp.updateMatrix();
        pores.setMatrixAt(i,stamp.matrix);
      }
      root.add(pores);
    }
    const centre = new THREE.Mesh(new THREE.SphereGeometry(nucleus ? .16 : .085,20,14), material(-.4));
    centre.scale.set(nucleus ? 1 : 2.6,1,1);
    root.add(centre);
    if (!nucleus) {
      for (let i=0;i<14;i++) {
        const a=i*2.39996, x=(i%5-2)*.074;
        const y=.3*Math.cos(a), z=.3*Math.sin(a);
        const path = new THREE.QuadraticBezierCurve3(new THREE.Vector3(x,y,z),new THREE.Vector3(x+.10,y*.55,z*.55),new THREE.Vector3(x+.09,y*.35,z*.46));
        root.add(new THREE.Mesh(new THREE.TubeGeometry(path,8,.022,6),material(.22)));
      }
      root.scale.x=long;
    }
  } else if (spec.make === "shell") {
    // Each membrane a thin shell (its outer and inner faces), the lumen a darker sphere inside, seen through the opening.
    const step = 0.075, layers = spec.layers || 1;
    for (let layer = 0; layer < layers; layer++) {
      const outer = 0.5 - layer * 2.2 * step;
      root.add(shell(outer, 0.08), shell(outer - step * 0.55, -0.05));
    }
    root.add(new THREE.Mesh(new THREE.SphereGeometry(0.5 - layers * 2.2 * step + step * 0.6, 28, 18), material(-0.45, { roughness: 0.7 })));
    root.scale.x = long; // an egg shape where its source gives a length beside the width
  } else if (spec.make === "coat") {
    // The vesicle's membrane, and knobs spread evenly over it (a Fibonacci lattice), reaching half a unit from its middle.
    root.add(new THREE.Mesh(new THREE.SphereGeometry(0.37, 32, 22), material(0.15)));
    const count = 72, knobs = new THREE.InstancedMesh(new THREE.SphereGeometry(0.1, 8, 6), material(-0.12), count), place = new THREE.Object3D();
    for (let index = 0; index < count; index++) {
      const y = 1 - (2 * (index + 0.5)) / count, ring = Math.sqrt(1 - y * y), turn = index * Math.PI * (3 - Math.sqrt(5));
      place.position.set(Math.cos(turn) * ring, y, Math.sin(turn) * ring).multiplyScalar(0.4);
      place.updateMatrix();
      knobs.setMatrixAt(index, place.matrix);
    }
    knobs.computeBoundingSphere();
    root.add(knobs);
  } else if (spec.make === "tubules") {
    // The sphere, a unit across, and three short tubules leaving it.
    root.add(new THREE.Mesh(new THREE.SphereGeometry(0.5, 36, 24), material(0)));
    for (const [x, y, z] of [[1, 0.25, -0.2], [-0.7, 0.1, -0.75], [-0.35, 0.35, 0.85]]) {
      const way = new THREE.Vector3(x, y, z).normalize(), tube = new THREE.Mesh(new THREE.CapsuleGeometry(0.12, 0.42, 4, 14), material(0.1));
      tube.quaternion.setFromUnitVectors(UP, way);
      tube.position.copy(way).multiplyScalar(0.62);
      root.add(tube);
    }
  } else if (spec.make === "capsule") {
    root.add(new THREE.Mesh(new THREE.CapsuleGeometry(0.5, long - 1, 8, 24).rotateZ(Math.PI / 2), material(0)));
  } else if (spec.make === "spindle") {
    // Turned round its long axis (x): half a unit in radius at its middle, down to a point at each end.
    const profile = Array.from({ length: 25 }, (_, index) => index / 12 - 1).map((t) => new THREE.Vector2(0.5 * (1 - Math.abs(t) ** 2.6), (t * long) / 2));
    root.add(new THREE.Mesh(new THREE.LatheGeometry(profile, 28).rotateZ(Math.PI / 2), material(0)));
  } else root.add(new THREE.Mesh(new THREE.SphereGeometry(0.5, 40, 28), material(0, { roughness: 0.3 })));
  const box = boxOf(root);
  const measure = spec.make === "envelope" ? {thick:1} : ["bridge","tubular-cristae","capsule","spindle","shell"].includes(spec.make) ? { across: spec.make === "bridge" ? box.max.y - box.min.y : 1, long } : { across: 1 };
  lighten(root);
  return { kind, root, box, measure, planes: [], materials: [...materialsOf(root)], words: spec.words, choice: spec.choice, simple: true };
}

/**
 * An instanced shape's geometry with fewer faces (a capsule, a sphere or a disc of three.js's own, made again by its own
 * parameters), for a shape of which a model draws dozens, each a few pixels across at the shelf's stop; null for any other.
 */
function plainer({ type, parameters: p }) {
  if (type === "CapsuleGeometry") return new THREE.CapsuleGeometry(p.radius, p.length ?? p.height, 2, 6);
  if (type === "SphereGeometry" && p.widthSegments > 8) return new THREE.SphereGeometry(p.radius, 8, 6);
  // A flat speck (the chromatin cut across): its upper face alone, all that is seen of it.
  if (type === "CylinderGeometry" && p.height < 0.2 * p.radiusTop) return new THREE.CircleGeometry(p.radiusTop, 6).rotateX(-Math.PI / 2).translate(0, p.height / 2, 0);
  return null;
}

/** The size of a plain sphere's mesh on the shelf: smooth to its rim at the size a chosen organelle is framed at, and no finer. */
const ROUND = [48, 32];

/**
 * A mesh of tubes as three.js's TubeGeometry lays them, a grid of rings of points, one tube or many joined in one, with
 * fewer rings: every second one, half of the faces, on thin round strands (the chromatin's, of six sides) and on a wall that stands
 * along a path (a sheet of the reticulum, a cisterna, of ten). A strand keeps all its sides: with every second one gone it broke into
 * dots where it lies in a cut face. The points kept are the tube's own. Null where the mesh is not such a grid.
 */
function plainerTubes(geometry) {
  const index = geometry.index?.array, sides = index?.length > 6 ? index[1] - index[0] - 1 : 0;
  if (!["BufferGeometry", "TubeGeometry"].includes(geometry.type) || ![6, 10].includes(sides) || index.length % (6 * sides)) return null;
  const along = 2;
  const across = sides + 1, out = [];
  let start = 0;
  const rings = index.length / (6 * sides), at = (ring) => index[6 * sides * ring];
  for (let ring = 1; ring <= rings; ring++) {
    if (ring < rings && at(ring) === at(ring - 1) + across) continue;
    // One strand: its rings from `start` to `ring`, the last of them its end.
    for (let from = start; from < ring; from += along) {
      const low = at(start) + (from - start) * across, high = at(start) + (Math.min(ring, from + along) - start) * across;
      for (let side = 0; side < sides; side++) out.push(low + side, high + side, low + side + 1, high + side, high + side + 1, low + side + 1);
    }
    start = ring;
  }
  const made = new THREE.BufferGeometry();
  for (const name of ["position", "normal"]) made.setAttribute(name, geometry.attributes[name]);
  return made.setIndex(out);
}

/**
 * A model made ready to stand on a shelf beside a dozen others and the whole bench (`shelfCeiling`, machines_layout.js): its solid
 * parts that differ only in shade joined into one mesh, each part's faces wearing its own shade (`fused`, coloured in `paintModel`),
 * which changes nothing that is seen; and, of the Cell view's models on a shelf that does not keep them whole, the small instanced
 * shapes and the strands with fewer faces (a simple model of the shelf's own keeps all of its faces everywhere). Nothing is moved, and no size changes. What is see-through, cut by a plane, made of lines or dots, or there only
 * to be pressed stays as it was built.
 */
function lighten(root, whole = true) {
  root.updateMatrixWorld(true);
  const inside = new THREE.Matrix4().copy(root.matrixWorld).invert(), groups = new Map();
  root.traverse((object) => {
    if (!object.isMesh || Array.isArray(object.material) || object.material.visible === false) return;
    const { material, geometry } = object;
    if (object.isInstancedMesh) {
      if (!whole) object.geometry = plainer(geometry) || geometry;
      return;
    }
    if (whole); // every face as its builder made it
    else if (geometry.type === "SphereGeometry" && geometry.parameters.widthSegments > ROUND[0] && geometry.parameters.phiLength === Math.PI * 2) object.geometry = new THREE.SphereGeometry(geometry.parameters.radius, ...ROUND);
    else object.geometry = plainerTubes(geometry) || geometry;
    if (!material.userData?.look || material.transparent || material.clippingPlanes?.length || material.userData.look.clip) return;
    const key = [material.type, material.side, material.roughness, material.metalness, material.flatShading].join("|");
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(object);
  });
  for (const list of groups.values()) {
    if (list.length < 2) continue;
    const position = [], normal = [], index = [], fused = [], point = new THREE.Vector3(), turn = new THREE.Matrix3(), place = new THREE.Matrix4();
    for (const object of list) {
      place.multiplyMatrices(inside, object.matrixWorld);
      turn.getNormalMatrix(place);
      const { attributes, index: own } = object.geometry, start = position.length / 3;
      for (let at = 0; at < attributes.position.count; at++) {
        position.push(...point.fromBufferAttribute(attributes.position, at).applyMatrix4(place));
        normal.push(...point.fromBufferAttribute(attributes.normal, at).applyMatrix3(turn).normalize());
      }
      for (let at = 0; at < (own ? own.count : attributes.position.count); at++) index.push(start + (own ? own.getX(at) : at));
      fused.push({ look: object.material.userData.look, start, count: attributes.position.count });
      object.removeFromParent();
    }
    const made = new THREE.BufferGeometry();
    made.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
    made.setAttribute("normal", new THREE.Float32BufferAttribute(normal, 3));
    made.setAttribute("color", new THREE.Float32BufferAttribute(new Float32Array(position.length), 3));
    made.setIndex(index);
    const material = list[0].material.clone();
    material.vertexColors = true;
    material.userData = { look: { ...list[0].material.userData.look }, fused: { colours: made.attributes.color, parts: fused } };
    root.add(new THREE.Mesh(made, material));
  }
}

/** The materials a model wears now, a material's twin with it. */
function materialsOf(root) {
  const materials = new Set();
  root.traverse((object) => {
    for (const material of [object.material].flat().filter(Boolean)) {
      materials.add(material);
      if (material.userData?.twin) materials.add(material.userData.twin);
    }
  });
  return materials;
}

/** The extent of a group's drawn objects, each copy of an instanced shape placed. */
function boxOf(root) {
  const box = new THREE.Box3(), matrix = new THREE.Matrix4(), one = new THREE.Box3();
  root.updateMatrixWorld(true);
  root.traverse((object) => {
    if (!object.geometry) return;
    object.geometry.computeBoundingBox();
    if (object.isInstancedMesh) {
      for (let index = 0; index < object.count; index++) {
        object.getMatrixAt(index, matrix);
        box.union(one.copy(object.geometry.boundingBox).applyMatrix4(matrix).applyMatrix4(object.matrixWorld));
      }
    } else box.union(one.copy(object.geometry.boundingBox).applyMatrix4(object.matrixWorld));
  });
  return box;
}

/** A mitochondrion as built: its body's length (its long axis) and width, in the cell's frame. */
function capsuleOf(root) {
  const body = root.children[0]?.children.find((object) => object.geometry?.type === "CapsuleGeometry");
  if (!body) return null;
  body.geometry.computeBoundingBox();
  const size = body.geometry.boundingBox.getSize(new THREE.Vector3());
  const long = Math.max(size.x, size.y, size.z), across = Math.min(size.x, size.y, size.z);
  return { long, across };
}

/**
 * How a model is scaled to the size its species' file states: along x, y and z, in the view's units for one of the cell's
 * frame. A sphere, a sheet and a stack keep the model's proportions; a mitochondrion takes the stated width across and
 * the stated length along its long axis (x, as the Cell view lays it).
 */
export function scaleFor(model, drawn) {
  if (!model?.measure || !drawn) return null;
  if (model.atSize) return new THREE.Vector3(1, 1, 1); // made at its size
  const { measure } = model;
  if (drawn.across !== undefined && drawn.long !== undefined && measure.long) return new THREE.Vector3(drawn.long / measure.long, drawn.across / measure.across, drawn.across / measure.across);
  for (const key of ["across", "thick", "cisterna"]) if (drawn[key] !== undefined && measure[key]) return new THREE.Vector3().setScalar(drawn[key] / measure[key]);
  return null;
}

/**
 * Sets a model on the shelf: centred on its place, its lowest point on the shelf, turned about the upright by `turn`, and
 * scaled; its clipping planes are moved with it once, so that the nucleus's wedge and a mitochondrion's cut open where they
 * did in the cell. Returns the holder (its id to be picked), and the extent it takes on the shelf, in the view's units.
 */
export function placeModel(model, { scale, turn = 0, at = new THREE.Vector3() }) {
  const centre = model.box.getCenter(new THREE.Vector3()).setY(model.box.min.y);
  const holder = new THREE.Group(), inner = new THREE.Group();
  inner.position.copy(centre).negate();
  inner.add(model.root);
  holder.add(inner);
  holder.position.copy(at);
  holder.quaternion.setFromAxisAngle(UP, turn);
  holder.scale.copy(scale);
  holder.updateMatrixWorld(true);
  const matrix = new THREE.Matrix4(), toWorld = new THREE.Matrix4().copy(holder.matrixWorld).multiply(new THREE.Matrix4().makeTranslation(-centre.x, -centre.y, -centre.z));
  for (const { plane, scale: factor } of model.planes) plane.applyMatrix4(matrix.copy(toWorld).multiply(new THREE.Matrix4().makeScale(factor, factor, factor)));
  const size = model.box.getSize(new THREE.Vector3()).multiply(scale);
  return { holder, size };
}

/** Colours the materials of a model from the page's palette: each its hue, lighter or darker by its shade, as the Cell view's are. */
export function paintModel(model, palette = {}) {
  const white = new THREE.Color(1, 1, 1), black = new THREE.Color(0, 0, 0);
  for (const material of model.materials) {
    const { look, fused } = material.userData || {};
    if (!look || !material.color) continue;
    const worn = ({ hue, shade }) => {
      const colour = new THREE.Color(palette[hue] || palette.ghost || "#8a96a3");
      return shade > 0 ? colour.lerp(white, shade) : shade < 0 ? colour.lerp(black, -shade) : colour;
    };
    if (!fused) {
      material.color.copy(worn(look));
      continue;
    }
    // Parts joined in one mesh: each part's faces in its own shade.
    material.color.set(1, 1, 1);
    for (const { look: own, start, count } of fused.parts) {
      const colour = worn(own);
      for (let at = start; at < start + count; at++) fused.colours.setXYZ(at, colour.r, colour.g, colour.b);
    }
    fused.colours.needsUpdate = true;
  }
}

/** What a frame pays to draw a group: draws and triangles of what it shows. */
export function costOf(root) {
  let draws = 0, triangles = 0;
  root.traverseVisible((object) => {
    if (!(object.isMesh || object.isLine || object.isPoints) || object.material.visible === false) return; // one there only to be pressed is not drawn
    const copies = object.isInstancedMesh ? object.count : 1;
    if (!copies) return;
    draws += 1;
    if (object.isMesh) triangles += ((object.geometry.index ? object.geometry.index.count : object.geometry.attributes.position.count) / 3) * copies;
  });
  return { draws, triangles: Math.round(triangles) };
}
