// The embryo's skin: the page's porcelain with the shades of the egg on it, dark above and pale below, and the furrows of its cells. The egg's ball and the net that
// follows it through life (life_figure.js) wear the same, read from the same thing, the place a point had on the egg; so one takes the other's place unseen.
//
// The cells are a tree of cuts (tools/lib/life_cells.mjs), each opening in its turn, from above downward: the shader finds the cell a place is in and how near its
// walls are, and sinks and turns the skin there. No cell is a mesh, so one cell and four thousand cost the same.

import * as THREE from "../three.js";
import { surfacesOf } from "./body_finish.js";

export const DIVISIONS = 12;
/** When each division begins, in seconds of the life as it plays, and how long it takes; after the first and the second it rests a while, whole, for the strip's stops. The real first is about 90 minutes after fertilisation at 23 degrees and the next follow by 20 to 30 (Zahn 2022). */
export const DIVIDES = [2.3, 4.6, 7.7, 9.0, 10.0, 10.8, 11.5, 12.1, 12.65, 13.15, 13.6, 14.05], TAKES = [1.1, 1.1, 1.0, 0.95, 0.9, 0.8, 0.75, 0.7, 0.65, 0.6, 0.6, 0.6];
const float = (v) => v.toFixed(4), list = (name, values) => `const float ${name}[${values.length}] = float[${values.length}](${values.map(float).join(", ")});`;

const CELLS = /* glsl */ `
uniform highp sampler2D uCuts; uniform float uAge, uWedge, uSunk; uniform vec4 uHollow; uniform vec3 uDark, uPale, uYolk;
${list("DIVIDES", DIVIDES)}
${list("TAKES", TAKES)}
float hashed(float n) { return fract(sin(n * 78.233) * 43758.5453); }
/** The furrows' ways bent a little, as living ones are; and the smaller the cells about them, the more they wind between them. */
vec3 bent(vec3 p, float fine) {
  p += 0.030 * sin(4.1 * p.yzx + vec3(0.4, 1.9, 3.1)) + 0.013 * sin(9.7 * p.zxy + vec3(2.2, 0.3, 4.4));
  return p + fine * (0.014 * sin(19.0 * p.yzx + vec3(1.2, 4.0, 2.6)) + 0.008 * sin(37.0 * p.zxy + vec3(5.1, 0.7, 3.3)));
}
/** How deep the skin lies under the round egg (x), its slope (yzw); how dark the furrow is there and the cell's own number, by "shade". */
vec4 furrows(vec3 at, out vec2 shade) {
  vec3 p = bent(at, smoothstep(8.5, 13.0, uAge)); float up = -at.x, open[12], off[12], many = 0.0, name = 1.0; vec3 way[12]; int node = 1, last = 0;
  shade = vec2(0.0);
  for (int g = 0; g < 12; g++) {
    vec4 cut = texelFetch(uCuts, ivec2(node & 63, node >> 6), 0);
    float by = DIVIDES[g] + 0.34 * TAKES[g] * (1.0 - up) + (g > 5 ? 0.9 * hashed(float(node)) * TAKES[g] : 0.0), much = smoothstep(by, by + TAKES[g], uAge);
    if (much <= 0.0) break;
    float d = dot(p, cut.xyz) - cut.w; int side = d > 0.0 ? 1 : 0;
    open[g] = much; off[g] = d; way[g] = side == 1 ? cut.xyz : -cut.xyz; many += much; node = 2 * node + side; last = g + 1;
    name = mix(name, float(node), step(0.5, much));
  }
  float size = exp2(-many / 3.0) * mix(1.25, 0.78, smoothstep(-0.7, 0.6, up)), fine = smoothstep(3.0, 8.0, many), wide = mix(0.15, 0.27, fine) * size, high = mix(0.085, 0.15, fine) * size; vec4 sum = vec4(0.0);
  for (int g = 0; g < last; g++) { float near = exp(-CREASE(off[g]) / wide) * open[g]; sum += vec4(-high * near, (high / wide) * near * way[g]); shade.x = max(shade.x, open[g] * exp(-abs(off[g]) / (mix(0.30, 0.42, fine) * wide))); }
  // The first cells are great and smooth with a furrow between. Many small ones press on each other: each is a dome from its walls to its middle, round at the corners.
  if (fine > 0.0) {
    float reach = 0.95 * size, all = 0.0; vec3 lean = vec3(0.0);
    for (int g = 0; g < last; g++) { float t = open[g] * max(0.0, 1.0 - CREASE(off[g]) / reach); all += t * t; lean += t * open[g] * way[g]; }
    float held = 1.0 / (1.0 + 0.5 * all), deep = mix(0.42, 0.24, smoothstep(7.5, 11.5, many)) * size; // the smallest lie almost smooth
    sum = mix(sum, vec4(-1.5 * deep * all * held, (3.0 * deep / reach) * held * held * lean), fine); shade.x = mix(shade.x, 0.85 * smoothstep(0.62, 1.12, all), fine);
  }
  shade.y = name;
  return sum * uSunk;
}
float edged(vec3 p) { return 0.05 * sin(3.1 * p.y + 1.7 * p.z) + 0.04 * sin(5.3 * p.z - 2.2 * p.y) + 0.02 * sin(11.0 * p.y + 7.0 * p.z); }
`;
/** Where the pale of the egg has got to: it stands still until the dark skin closes over it (NF 10 to 12.5), the back's side first. */
const PIGMENT = /* glsl */ `
vec3 shadeOf(vec3 p, vec2 cell, float inside, out float lip) {
  float over = smoothstep(20.0, 23.0, uAge), up = -p.x + edged(p) * (1.0 - 0.7 * over) + 0.30 * over * p.y * (1.0 - over), edge = mix(0.04, -1.16, over), dark = smoothstep(edge - mix(0.2, 0.05, over), edge + mix(0.2, 0.05, over), up);
  lip = smoothstep(20.2, 21.0, uAge) * (1.0 - smoothstep(22.6, 23.4, uAge)) * smoothstep(-0.8 + 1.8 * (1.0 - smoothstep(20.2, 21.6, uAge)), 0.2 + 1.8 * (1.0 - smoothstep(20.2, 21.6, uAge)), p.y) * exp(-pow((up - edge) / 0.05, 2.0));
  vec3 skin = mix(uPale, uDark, dark); float own = hashed(cell.y) - 0.5;
  skin *= 1.0 + mix(0.16, 0.52 * dark, smoothstep(60.0, 900.0, cell.y)) * own * smoothstep(2.0, 40.0, cell.y) * uSunk;
  skin = mix(skin, uYolk * (1.0 + 0.12 * own), inside);
  // Pigment lies in grains, and the closed embryo is paler beneath than above: the picture's shades, by descriptions.
  float grain = hashed(dot(floor(p * 90.0), vec3(1.0, 57.0, 113.0))) - 0.5; skin *= 1.0 + 0.10 * grain * dark;
  skin = mix(skin, mix(uDark, uPale, 0.42), smoothstep(22.5, 26.0, uAge) * (1.0 - smoothstep(-0.8, 0.35, normalize(vFacing).y)) * 0.85);
  // A furrow is new skin, paler than the old while it is cut, and shut from the light.
  skin = mix(skin, mix(skin, uPale, 0.22 * (1.0 - dark * smoothstep(60.0, 900.0, cell.y))) * mix(0.55, 0.30, dark * smoothstep(60.0, 900.0, cell.y)), clamp(cell.x, 0.0, 1.0) * uSunk);
  // The closed skin is thinner and greyer than the egg's.
  skin = mix(skin, mix(vec3(dot(skin, vec3(0.33))), uPale, 0.16), 0.34 * smoothstep(21.5, 25.0, uAge));
  return skin * (1.0 - 0.6 * lip);
}
`;

/** The blocks that form along its sides, from the head end back, as low swellings of the still dark skin: how the skin leans over them (x, y) and how near a seam it is
 *  (z), and how much lighter it is there while the block is still coming up (w): its height is seen first, the dark between it and the next after. They stand straight at first and bend into chevrons as the body draws out. They lie where the tadpole's muscle blocks are drawn once it is clear (tools/lib/life_files.mjs), about; how many there are is the picture's choice. */
const BLOCKS = /* glsl */ `
varying vec3 vPlace; uniform float uLong;
vec4 blocksAt(vec3 p) {
  float much = smoothstep(24.2, 26.0, uAge); if (much <= 0.0) return vec4(0.0);
  // Early ones are few, short and stand high beside the folds; more come behind them as the tail grows, until they lie as the muscle blocks do.
  float grown = smoothstep(25.6, 30.0, uAge), tail = max(uLong / 1.035 - 90.0, 20.0), g = clamp((p.x - 90.0) / tail, 0.0, 1.0), high = mix(12.0, 15.0, grown) * pow(1.0 - g, 0.62) + 1.0, v = (p.y - mix(mix(29.0, 18.4, smoothstep(25.0, 28.0, uAge)), 16.0, smoothstep(98.0, 122.0, p.x))) / high;
  float bend = mix(0.10, 0.62, smoothstep(25.4, 30.0, uAge)), one = mix(6.4, (max(118.0, 90.0 + 0.975 * tail) - 37.0) / 24.0, grown), at = (p.x - bend * high * abs(v) + 0.32 * bend * high - 37.0) / one, formed = 24.0 * smoothstep(24.2, 29.5, uAge);
  // Each forms as a whole, one after another; round at its four sides, so that it swells from the skin and is not cut into it.
  float own = floor(at), t = 2.0 * fract(at) - 1.0, side = clamp(abs(v) / 0.98, 0.0, 1.0);
  much *= smoothstep(0.0, 0.8, at) * smoothstep(own - 0.6, own + 3.0, formed) * step(at, 24.0) * (1.0 - uClearing);
  float domed = (1.0 - side * side) * (1.0 - side * side), lean = -t * (1.0 - t * t) * (1.0 - t * t) * 3.2, risen = smoothstep(0.5, 6.5, formed - own + 8.0 * grown);
  return much * vec4(-0.30 * mix(0.35, 1.0, risen) * lean * domed, 0.85 * mix(0.6, 1.0, risen) * sign(v) * side * (1.0 - side * side) * (1.0 - t * t * t * t), 0.55 * risen * risen * domed * pow(abs(t), 6.0), 0.16 * (1.0 - risen) * domed * (1.0 - t * t));
}
`;

/** A crease as the light finds it is sharp; as the ball's own points lie it is blunt, by about their spacing, or their triangles would saw across it. */
const CREASE = { sharp: "#define CREASE(d) abs(d)\n", blunt: (spacing) => `#define CREASE(d) sqrt((d) * (d) + ${(3.2 * spacing * spacing).toFixed(6)})\n` };

/** What every embryo skin on the page reads: one set of numbers. */
export const skinUniforms = () => ({ uCuts: { value: null }, uAge: { value: 0 }, uWedge: { value: 0 }, uSunk: { value: 1 }, uStand: { value: 1 }, uTurn: { value: 0 }, uClearing: { value: 0 }, uLong: { value: 121 }, uLift: { value: 0 }, uHollow: { value: new THREE.Vector4(0.34, 0.47, 0.6, 0) }, uDark: { value: new THREE.Color(0x56504a) }, uPale: { value: new THREE.Color(0xe5dcc6) }, uYolk: { value: new THREE.Color(0xeae0cb) } });

export function cutsTexture(whole) {
  const side = 64, data = Float32Array.from(whole, (v) => v / 32000), texture = new THREE.DataTexture(data, side, side, THREE.RGBAFormat, THREE.FloatType);
  Object.assign(texture, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false, needsUpdate: true });
  return texture;
}

/**
 * The surface at a level. `on`: "ball" (the egg's own ball, sunk at its furrows), "within" (the faces of the opened quarter and the hollow's wall) or "net" (the net
 * that follows it, which has its place on the egg as `birth`, and clears).
 */
export function embryoSurface(level, { lamps, uniforms, on, spacing = 0.02 }) {
  const [layer] = surfacesOf(level, { kind: "organ", of: "organ", lamps }), { material } = layer, before = material.onBeforeCompile, key = material.customProgramCacheKey();
  material.side = on === "within" ? THREE.DoubleSide : THREE.FrontSide;
  if (on === "net") Object.assign(material, { depthWrite: true, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -4 });
  material.userData.noContact = on === "within";
  // Cut yolk is matt: the glaze, and the cold room it mirrors, are the outer skin's alone.
  if (on === "within") Object.assign(material, { clearcoat: 0, sheen: 0, specularIntensity: 0.25, roughness: 0.92 });
  material.onBeforeCompile = (shader) => {
    before(shader);
    Object.assign(shader.uniforms, uniforms);
    const told = "varying vec3 vBirth; varying vec3 vFacing; varying float vWithin;", head = `${CREASE.sharp}${told}\n${CELLS}`;
    shader.vertexShader = shader.vertexShader.replace("#include <common>", `#include <common>\n${CREASE.blunt(spacing)}${told}\n${CELLS}\n${on === "net" ? "attribute vec3 birth; uniform float uLift; varying vec3 vPlace;" : on === "within" ? "attribute float part; uniform float uTurn;" : "uniform float uStand;"}`).replace("#include <beginnormal_vertex>", {
      ball: "#include <beginnormal_vertex>\nvBirth = position; vFacing = position; vWithin = 0.0;",
      net: "#include <beginnormal_vertex>\nvBirth = birth; vFacing = normal; vWithin = 0.0; vPlace = position;",
      // Two half discs that stand at the quarter's two sides, and the hollow's own wall.
      within: `vec3 objectNormal = normal; vec3 placed = position;
if (part < 1.5) { float a = uTurn + (part < 0.5 ? 1.0 : -1.0) * uWedge; placed = vec3(position.x, position.y * cos(a), position.y * sin(a)); objectNormal = vec3(0.0, -sin(a), cos(a)) * (part < 0.5 ? -1.0 : 1.0); }
else { placed = vec3(-uHollow.x - position.x * uHollow.y, position.yz * uHollow.z); objectNormal = normalize(vec3(position.x / uHollow.y, -position.yz / uHollow.z)); }
vBirth = placed; vFacing = objectNormal; vWithin = part + 1.0;`,
    }[on]).replace("#include <begin_vertex>", (text) => `${text}\n${on === "ball" ? "{ vec2 told; transformed = position * (1.0 + uStand * furrows(position, told).x); }" : on === "within" ? "transformed = placed;" : "transformed += normal * uLift;"}`);
    shader.fragmentShader = shader.fragmentShader.replace("#include <common>", `#include <common>\n${head}\n${PIGMENT}\nuniform mat3 normalMatrix; uniform float uTurn, uClearing;${on === "net" ? BLOCKS : ""}`)
      .replace("float veinHere = VEIN;", `float veinHere = VEIN;
vec2 cell; float lip; float within = step(0.5, vWithin);
${on === "net" ? "" : `{ float a = atan(vBirth.z, vBirth.y) - uTurn; a = abs(atan(sin(a), cos(a))); vec3 h = vec3((-vBirth.x - uHollow.x) / uHollow.y, vBirth.yz / uHollow.z);
  ${on === "ball" ? "if (a < uWedge) discard;" : "if (uWedge < 0.002 || (vWithin < 2.5 && dot(h, h) < 1.0) || (vWithin > 2.5 && (a < uWedge || dot(vBirth, vBirth) > 0.999))) discard;"} }`}
vec4 sunk = furrows(vBirth, cell); float rind = within * (1.0 - smoothstep(0.955, 0.985, length(vBirth)));
diffuseColor.rgb = shadeOf(normalize(vBirth), cell, rind, lip);
${on === "within" ? "if (vWithin > 2.5) diffuseColor.rgb *= 0.80;" : on === "net" ? "vec4 block = blocksAt(vPlace); diffuseColor.rgb *= 1.0 - 0.34 * block.z + block.w;" : ""}`)
      // The two faces of the opening light each other, warm, as pale walls do: least at the bottom of the fold and in the hollow.
      .replace("#include <emissivemap_fragment>", `#include <emissivemap_fragment>${on === "within" ? "\ntotalEmissiveRadiance += diffuseColor.rgb * diffuseColor.rgb * (vWithin > 2.5 ? 0.10 : 0.34 * smoothstep(-0.1, 0.8, length(vBirth.yz)));" : ""}`)
      .replace("#include <normal_fragment_maps>", `#include <normal_fragment_maps>
{ vec3 face = normalize(vFacing), slope = sunk.yzw * ${on === "within" ? "1.35" : "1.0"}; ${on === "net" ? "slope.xy += block.xy;" : ""} slope -= dot(slope, face) * face; vec3 turned = normalize(face - slope); normal = normalize(normalMatrix * turned) * ${on === "within" ? "(gl_FrontFacing ? 1.0 : 1.0)" : "1.0"}; nonPerturbedNormal = normal; }`);
    // A great cell is wet and smooth; small ones, and the skin that closes over, are satin: their gleams would outshout their shapes.
    if (on !== "within") shader.fragmentShader = shader.fragmentShader.replace("#include <lights_physical_fragment>", "#include <lights_physical_fragment>\n{ float satin = smoothstep(11.0, 14.5, uAge); material.roughness = mix(material.roughness, max(material.roughness, 0.56), satin);\n#ifdef USE_CLEARCOAT\nmaterial.clearcoat *= 1.0 - 0.55 * satin; material.clearcoatRoughness = mix(material.clearcoatRoughness, max(material.clearcoatRoughness, 0.30), satin);\n#endif\n}");
    if (on === "net") shader.fragmentShader = shader.fragmentShader.replace("#include <opaque_fragment>", `{ float nv = clamp(dot(normalize(vViewPosition), normal), 0.0, 1.0); float clear = clamp(uClearing * 1.9 - 0.9 * (1.0 - clamp(vPlace.x / uLong, 0.0, 1.0)), 0.0, 1.0); // from the tail forward
  diffuseColor.a = opacity * (1.0 - smoothstep(0.0, 1.0, clear * 1.6 - 0.6 * (1.0 - nv))); }\n#include <opaque_fragment>`);
  };
  material.customProgramCacheKey = () => `${key}|embryo ${on}`;
  return { ...layer, order: on === "net" ? 6 : 0 };
}

/**
 * The form alone, matt and grey in a grey outline, as the page's other placeholders stand: how it looks where the page's colours say a status, a flux shows or a saved
 * run plays. No lamp, no glass, nothing within, and nothing that would look finished. `on`: "ball" (with its furrows), "net" or "blade" (a fin or a web, whose
 * outline is its free edge). `line`: the outline alone, the form's back faces drawn that much larger behind it.
 */
export function plainSurface(on, uniforms, { spacing = 0.02, line = false } = {}) {
  const ball = on === "ball", blade = on === "blade", material = new THREE.ShaderMaterial({
    uniforms: { ...uniforms, uFill: { value: new THREE.Color() }, uLine: { value: new THREE.Color() }, uBroad: { value: new THREE.Vector2() } }, toneMapped: false, side: line ? THREE.BackSide : blade ? THREE.DoubleSide : THREE.FrontSide,
    vertexShader: `${blade ? "attribute vec4 marks; varying float vEdge;\n" : ""}uniform vec2 uBroad; varying vec3 vN, vV, vBirth;\n${ball ? `uniform float uStand;\n${CREASE.blunt(spacing)}${CELLS}` : ""}
void main() { vec3 p = position; vBirth = position; ${blade ? "vEdge = 4.0 * (1.0 - marks.x);" : ""} ${ball ? "vec2 told; p *= 1.0 + uStand * furrows(position, told).x;" : ""} vec4 at = modelViewMatrix * vec4(p, 1.0); vN = normalMatrix * normal; vV = -at.xyz; gl_Position = projectionMatrix * at;
${line ? "vec2 out2 = (projectionMatrix * vec4(vN, 0.0)).xy; gl_Position.xy += out2 / max(length(out2), 1e-6) * uBroad * gl_Position.w;" : ""} }`,
    fragmentShader: line ? "uniform vec3 uLine; void main() { gl_FragColor = vec4(uLine, 1.0);\n#include <colorspace_fragment>\n}" : `uniform vec3 uFill, uLine; varying vec3 vN, vV, vBirth; ${blade ? "varying float vEdge;" : ""}\n${ball ? `${CREASE.sharp}${CELLS}` : ""}
void main() { float nv = abs(dot(normalize(vN), normalize(vV))), line = ${blade ? "1.0 - smoothstep(1.2, 2.0, vEdge / max(fwidth(vEdge), 1e-5))" : "0.55 * (1.0 - smoothstep(0.08, 0.5, nv))"}; ${ball ? "vec2 told; furrows(vBirth, told); line = max(line, 0.62 * smoothstep(0.45, 0.9, told.x));" : ""} gl_FragColor = vec4(mix(uFill, uLine, line), 1.0);\n#include <colorspace_fragment>\n}`,
  });
  material.userData = { sketch: true, noContact: true };
  return material;
}
/** How broad the outline is, in the page's pixels: as the page's other outlines (outline_parts.js, LINE). */
const BROAD = 1.4;
/** Its two colours, from the page's own, and its outline for a picture `size` of so many of the page's pixels. */
export function plainColours(material, palette, { width, height }) { const { uFill, uLine, uBroad } = material.uniforms; uLine.value.set(palette.ghost); uFill.value.set(palette.bgRaised).lerp(uLine.value, 0.16); uBroad.value.set((2 * BROAD) / width, (2 * BROAD) / height); }

/** The egg's ball, its triangles all about as large: six faces of a cube drawn out to a ball, `n` steps along each. */
export function ballGeometry(n) {
  const one = (n + 1) ** 2, position = new Float32Array(18 * one), marks = new Float32Array(24 * one), index = new Uint32Array(36 * n * n), at = Array.from({ length: n + 1 }, (_, i) => Math.tan(((2 * i) / n - 1) * (Math.PI / 4)));
  for (let side = 0, v = 0, f = 0; side < 6; side++) {
    const x = side >> 1, y = (x + 1) % 3, z = (x + 2) % 3, sign = side & 1 ? 1 : -1, first = v;
    for (let i = 0; i <= n; i++) for (let j = 0; j <= n; j++, v++) {
      const l = Math.sqrt(1 + at[i] * at[i] + at[j] * at[j]), p = 3 * v;
      position[p + x] = sign / l; position[p + y] = at[i] / l; position[p + z] = at[j] / l; marks[4 * v] = 1; marks[4 * v + 1] = 0.1;
    }
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++, f += 6) {
      const a = first + i * (n + 1) + j, b = a + 1, c = a + n + 1, d = c + 1, [p, q] = sign > 0 ? [c, b] : [b, c];
      index[f] = a; index[f + 1] = p; index[f + 2] = q; index[f + 3] = b; index[f + 4] = sign > 0 ? c : d; index[f + 5] = sign > 0 ? d : c;
    }
  }
  const geometry = new THREE.BufferGeometry(), places = new THREE.BufferAttribute(position, 3);
  geometry.setAttribute("position", places); geometry.setAttribute("normal", places); geometry.setAttribute("marks", new THREE.BufferAttribute(marks, 4)); geometry.setIndex(new THREE.BufferAttribute(index, 1));
  geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1.05);
  return geometry;
}

/** What is within: the two faces of the opened quarter, and the wall of the hollow. */
export function withinGeometry(n) {
  const sheets = [[n, 0], [n, 1], [2 * n, 2]], count = 2 * (n + 1) ** 2 + (n + 1) * (2 * n + 1), position = new Float32Array(3 * count), normal = new Float32Array(3 * count), part = new Float32Array(count), marks = new Float32Array(4 * count), index = new Uint32Array(24 * n * n);
  let v = 0, f = 0;
  for (const [m, of] of sheets) for (let i = 0; i <= n; i++) for (let j = 0; j <= m; j++, v++) {
    const wall = of === 2, r = 0.999 * (i / n), a = (Math.PI * (wall ? i : j)) / n, b = (Math.PI * j) / n, p = 3 * v, c = Math.cos(a), s = Math.sin(a);
    position[p] = wall ? c : -r * c; position[p + 1] = wall ? s * Math.cos(b) : r * s; position[p + 2] = wall ? s * Math.sin(b) : 0;
    normal[p + 2] = 1; part[v] = of; marks[4 * v] = wall ? 0.75 : 1; marks[4 * v + 1] = 0.1;
    if (i && j) { index[f++] = v; index[f++] = v - 1; index[f++] = v - m - 2; index[f++] = v; index[f++] = v - m - 2; index[f++] = v - m - 1; }
  }
  const geometry = new THREE.BufferGeometry();
  for (const [name, list, size] of [["position", position, 3], ["normal", normal, 3], ["part", part, 1], ["marks", marks, 4]]) geometry.setAttribute(name, new THREE.BufferAttribute(list, size));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1.05);
  return geometry;
}
