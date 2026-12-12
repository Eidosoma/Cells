// A flagellum's thread drawn in its form, bent into the bundle by rule, on the graphics card (docs/spatial_replay_v2/
// VIEWER_AND_PACKAGER.md, section 19.5). The picture's own: what a thread's form and its place in the bundle are at a time
// is worked out elsewhere (filament_forms.js); here they are drawn, with nothing made at a frame.
//
//   ThreadForms  one for a model's turning parts: two textures and the forms to draw with
//     spines     each thread's centreline in the bundle, in its foot's frame (where it never changes), for each end of
//                the rod the bundle may stand behind: SAMPLES places and normals along it, written once
//     state      each thread's state at the frame placed: its turn, its weight in the bundle, the bundle's end, the
//                drawing's start along it, three forms' signed wavenumber and radius with two fronts, and how much of its
//                swept room shows: sixteen numbers a part, written at each frame
//     formed     a material's vertices moved onto the thread: the centreline (straight along the part's axis, blended
//                with the bundled one by the weight), the helix about it in the forms along it, turned by the part's own
//                turn, and a tube about that; or, for the room the helix turns in (`sheath`), a tube about the centreline
//                as wide as the helix and the thread together
//     line, tube one geometry each, made once: a point (or a ring of the tube) at each length along the thread
//     raycast    a press on a thread, found on the processor along its centreline as it is drawn now
//
// Each thread's instance stands by its foot's frame (the body's frame and its mount, not the part's turned frame): its turn
// about its own centreline is the part's recorded angle, read by the model from the frame the reader composes, and nothing
// else turns it.

import * as T from "../three.js";

/** How many places along a thread's centreline in the bundle are kept: HOOK_SAMPLES + 1 along the hook, the rest along the filament. */
export const SAMPLES = 32;
const HOOK_SAMPLES = 4;
/** How many points of a line, or rings of a tube, a turn of the thread's tightest form is drawn with. */
const PER_TURN = 14;
/** How far either side of a front the helix's radius eases, as a share of the outer form's pitch (the picture's own). */
const FRONT_EASE = 0.1;
const STATE = 16; // the numbers of each part's state

const FORM_COMMON = /* glsl */ `
uniform sampler2D uSpSpine;
uniform sampler2D uSpState;
uniform float uSpLength;
uniform float uSpHook;
uniform float uSpThread;
uniform float uSpEase;
uniform float uSpSheath;
uniform float uSpOnePart;
attribute float aSpS;
attribute vec2 aSpA;
attribute float aSpPart;
vec3 spP;
vec3 spN;
bool spDone = false;
vec4 spTexel(sampler2D t, int x, int y) { return texelFetch(t, ivec2(x, y), 0); }
// The index along the kept centreline of a length s along the thread: the hook's samples first, then the filament's.
float spIndex(float s) {
  float h = max(uSpHook, 1e-12);
  if (s <= h) return clamp(s / h, 0.0, 1.0) * ${HOOK_SAMPLES}.0;
  return ${HOOK_SAMPLES}.0 + clamp((s - h) / max(uSpLength - h, 1e-12), 0.0, 1.0) * ${SAMPLES - 1 - HOOK_SAMPLES}.0;
}
void spForm() {
  spDone = true;
  int part = uSpOnePart >= 0.0 ? int(uSpOnePart + 0.5) : int(aSpPart + 0.5);
  vec4 s0 = spTexel(uSpState, 0, part), s1 = spTexel(uSpState, 1, part), s2 = spTexel(uSpState, 2, part);
  float turn = s0.x, w = s0.y, side = s0.z, s = aSpS;
  // The centreline at s: straight along +y, blended with the one in the bundle behind the end the state names.
  float u = spIndex(s);
  int i = int(min(floor(u), ${SAMPLES - 2}.0));
  float f = u - float(i);
  int base = side < 0.0 ? ${2 * SAMPLES} : 0;
  vec3 a = spTexel(uSpSpine, base + 2 * i, part).xyz, b = spTexel(uSpSpine, base + 2 * i + 2, part).xyz;
  vec3 na = spTexel(uSpSpine, base + 2 * i + 1, part).xyz, nb = spTexel(uSpSpine, base + 2 * i + 3, part).xyz;
  vec3 c = mix(vec3(0.0, s, 0.0), mix(a, b, f), w);
  vec3 bentT = b - a;
  bentT = dot(bentT, bentT) > 0.0 ? normalize(bentT) : vec3(0.0, 1.0, 0.0);
  vec3 t = normalize(mix(vec3(0.0, 1.0, 0.0), bentT, w));
  vec3 n = mix(vec3(0.0, 0.0, -1.0), mix(na, nb, f), w);
  n = n - dot(n, t) * t;
  n = dot(n, n) > 1e-12 ? normalize(n) : normalize(cross(t, abs(t.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0)));
  vec3 bn = cross(t, n);
  // The filament past the hook: three forms from the foot out, a front between each two.
  float q = max(0.0, s - uSpHook);
  float k0 = s1.x, r0 = s1.y, k1 = s1.z, r1 = s1.w, k2 = s2.x, r2 = s2.y, f1 = s2.z, f2 = max(s2.w, s2.z);
  float phase = turn + k0 * min(q, f1) + k1 * clamp(q - f1, 0.0, f2 - f1) + k2 * max(q - f2, 0.0);
  float k = q < f1 ? k0 : (q < f2 ? k1 : k2);
  float e1 = uSpEase * 6.2831853 / max(abs(k1), 1e-12), e2 = uSpEase * 6.2831853 / max(abs(k2), 1e-12);
  float r = mix(mix(r0, r1, smoothstep(f1 - e1, f1 + e1, q)), r2, smoothstep(f2 - e2, f2 + e2, q));
  // It opens over its first half turn past the hook, as the Scope view's thread does.
  float open = clamp(q / max(0.5 * 6.2831853 / max(abs(k0), 1e-12), 1e-12), 0.0, 1.0) * step(uSpHook, s);
  vec3 radial = cos(phase) * n + sin(phase) * bn;
  vec3 centre = c, along = t, out1;
  float tube = uSpThread;
  if (uSpSheath > 0.5) {
    // The room the helix turns in: a tube about the centreline, as wide as the helix and the thread together.
    tube = r * open + uSpThread;
    out1 = n;
  } else {
    centre = c + (r * open) * radial;
    along = normalize(t + (r * open * k) * (cos(phase) * bn - sin(phase) * n));
    out1 = radial - dot(radial, along) * along;
    out1 = dot(out1, out1) > 1e-12 ? normalize(out1) : n;
  }
  vec3 out2 = cross(along, out1);
  spN = aSpA.x * out1 + aSpA.y * out2;
  spP = centre + tube * spN;
  if (dot(spN, spN) < 1e-12) spN = out1;
}
`;

/** Lengths along a thread at which its line's points (or its tube's rings) stand: the hook's, then the filament's, tightest form PER_TURN to a turn. */
function lengthsOf(hook, length, tightest, double = false) {
  const steps = Math.max(24, Math.ceil(((length - hook) / tightest) * PER_TURN)) * (double ? 2 : 1), out = [0];
  for (let k = 1; k <= HOOK_SAMPLES; k += 1) out.push((hook * k) / HOOK_SAMPLES);
  for (let k = 1; k <= steps; k += 1) out.push(hook + ((length - hook) * k) / steps);
  return out;
}

/** A point of a centreline at a length along it, from samples kept by length (`at`, ascending): into `out`. */
function along(points, at, s, out) {
  let k = 0;
  while (k + 2 < at.length && at[k + 1] < s) k += 1;
  const f = at[k + 1] > at[k] ? Math.min(1, Math.max(0, (s - at[k]) / (at[k + 1] - at[k]))) : 0;
  return out.lerpVectors(points[k], points[k + 1], f);
}

export class ThreadForms {
  /**
   * `filament` is the species' forms (filament_forms.js, filamentOf), in the run's length unit; `count` the turning parts;
   * `length` the thread's whole length with its hook and `radius` the thread's own, in the run's length unit.
   */
  constructor(filament, count, length, radius) {
    this.filament = filament;
    this.count = Math.max(1, count);
    this.hook = Math.min(filament.hook.length, length / 4);
    this.length = length;
    this.radius = radius;
    this.tightest = Math.min(...filament.forms.map((form) => form.pitch));
    this.spineData = new Float32Array(this.count * 4 * SAMPLES * 4);
    this.spines = this.texture(this.spineData, 4 * SAMPLES);
    this.stateData = new Float32Array(this.count * STATE);
    this.states = this.texture(this.stateData, STATE / 4);
    this.uniforms = { uSpSpine: { value: this.spines }, uSpState: { value: this.states }, uSpLength: { value: length }, uSpHook: { value: this.hook }, uSpThread: { value: radius }, uSpEase: { value: FRONT_EASE }, uSpSheath: { value: 0 }, uSpOnePart: { value: -1 } };
    this.sheathUniforms = { ...this.uniforms, uSpSheath: { value: 1 } };
    // Kept on the processor too, for a press: each part's centreline for each end, as places and normals in its foot's frame.
    this.kept = new Float64Array(this.count * 2 * SAMPLES * 3);
    this.keptNormals = new Float64Array(this.count * 2 * SAMPLES * 3);
    this.at = Float64Array.from({ length: SAMPLES }, (_, k) => (k <= HOOK_SAMPLES ? (this.hook * k) / HOOK_SAMPLES : this.hook + ((length - this.hook) * (k - HOOK_SAMPLES)) / (SAMPLES - 1 - HOOK_SAMPLES)));
  }

  texture(data, width) {
    const texture = new T.DataTexture(data, width, this.count, T.RGBAFormat, T.FloatType);
    texture.minFilter = texture.magFilter = T.NearestFilter;
    texture.generateMipmaps = false;
    texture.needsUpdate = true;
    return texture;
  }

  /**
   * Part p's centreline in the bundle behind each end of its rod (`end` +1: the end at +axis), written once into the
   * texture, in its foot's frame: from its foot through the hook, which turns it from its part's axis (`out`) towards the
   * way back along the rod, back along the rod clear of the envelope (`clear` from the rod's own axis: its radius, the
   * widest form's helix and the thread's own), converging onto the line of the rod's axis over one swimming form's pitch
   * past the rod's end, then along that line. All in the body's frame: the rod's middle `centre`, its unit `axis`, its half
   * length between its ends' centres `half`, its `radius`; the foot `foot` and the part's way out `out`; `toFoot` the
   * matrix from the body's frame to the foot's (its +y the way out).
   */
  writeSpine(p, { centre, axis, half, radius, clear, foot, out, toFoot, pitch }) {
    const ax = new T.Vector3(...axis), mid = new T.Vector3(...centre), F = new T.Vector3(...foot), o = new T.Vector3(...out).normalize();
    for (const end of [1, -1]) {
      const b = ax.clone().multiplyScalar(end), tip = mid.clone().addScaledVector(b, half + radius);
      const alongOf = (point) => point.clone().sub(mid).dot(b), radialOf = (point) => point.clone().sub(mid).addScaledVector(b, -alongOf(point));
      // The way out from the rod's axis at the foot (any square to the axis where the foot stands on it).
      let away = radialOf(F);
      if (away.lengthSq() < (radius * 1e-6) ** 2) away = new T.Vector3().crossVectors(b, Math.abs(b.x) < 0.9 ? new T.Vector3(1, 0, 0) : new T.Vector3(0, 1, 0));
      away.normalize();
      // Where the filament heads past the hook: back along the rod, at the clearance, or straight onto the line behind
      // where the foot stands beyond the rod's end already.
      const beyond = alongOf(F) >= half + radius - 1e-9 * radius;
      const marks = [];
      const hookEnd = F.clone().addScaledVector(o, this.hook);
      if (!beyond) {
        const climb = Math.max(0, clear - radialOf(hookEnd).length());
        marks.push(mid.clone().addScaledVector(b, Math.min(alongOf(hookEnd) + climb, half + radius)).addScaledVector(away, clear));
        if (alongOf(marks[0]) < half + radius) marks.push(mid.clone().addScaledVector(b, half + radius).addScaledVector(away, clear));
      }
      marks.push(tip.clone().addScaledVector(b, pitch));
      marks.push(tip.clone().addScaledVector(b, pitch + this.length * 2));
      const heading = marks[0].clone().sub(hookEnd).normalize();
      // The hook: an arc of its length from the way out to the heading; then a smooth curve through the marks.
      const points = [], at = [];
      const turnAngle = Math.acos(Math.max(-1, Math.min(1, o.dot(heading)))), about = new T.Vector3().crossVectors(o, heading);
      if (about.lengthSq() < 1e-18) about.copy(away).cross(o);
      about.normalize();
      for (let k = 0; k <= 16; k += 1) {
        const f = k / 16, dir = o.clone().applyAxisAngle(about, turnAngle * f);
        // The arc's point at length h f: the integral of its direction, done by the arc's own formula.
        const chord = turnAngle > 1e-9 ? new T.Vector3().copy(o).multiplyScalar(Math.sin(turnAngle * f) / turnAngle).add(new T.Vector3().crossVectors(about, o).multiplyScalar((1 - Math.cos(turnAngle * f)) / turnAngle)) : o.clone().multiplyScalar(f);
        points.push(F.clone().addScaledVector(chord, this.hook));
        void dir;
      }
      const curve = new T.CatmullRomCurve3([points.at(-1).clone().addScaledVector(heading, -this.hook), points.at(-1), points.at(-1).clone().addScaledVector(heading, Math.min(this.hook * 4, this.length / 8)), ...marks], false, "centripetal");
      const dense = curve.getSpacedPoints(800);
      // From the hook's end on (the curve's first point is a phantom before it).
      let start = 0;
      for (let k = 0; k < dense.length; k += 1) if (dense[k].distanceTo(points.at(-1)) < dense[start].distanceTo(points.at(-1))) start = k;
      const path = [...points, ...dense.slice(start + 1)];
      // Lengths along the path.
      let run = 0;
      at.push(0);
      for (let k = 1; k < path.length; k += 1) at.push((run += path[k].distanceTo(path[k - 1])));
      // Long enough: carried on straight where the path ends.
      const last = path.at(-1), lastWay = last.clone().sub(path.at(-2)).normalize();
      if (run < this.length) (path.push(last.clone().addScaledVector(lastWay, this.length - run + this.hook)), at.push(this.length + this.hook));
      // The kept samples by length, in the foot's frame, with normals carried along without twist from (0, 0, -1) at the foot.
      const places = Array.from(this.at, (s) => along(path, at, s, new T.Vector3()).applyMatrix4(toFoot));
      const normals = [];
      let normal = new T.Vector3(0, 0, -1), tangent = places[1].clone().sub(places[0]).normalize();
      normal.addScaledVector(tangent, -normal.dot(tangent)).normalize();
      for (let k = 0; k < SAMPLES; k += 1) {
        if (k > 0) {
          // Double reflection (Wang and others, 2008): a frame carried along a curve without turning about it.
          const next = places[Math.min(k + 1, SAMPLES - 1)].clone().sub(places[k - 1]).normalize(), v1 = places[k].clone().sub(places[k - 1]), c1 = v1.dot(v1);
          if (c1 > 0) {
            const rl = normal.clone().addScaledVector(v1, (-2 / c1) * v1.dot(normal)), tl = tangent.clone().addScaledVector(v1, (-2 / c1) * v1.dot(tangent)), v2 = next.clone().sub(tl), c2 = v2.dot(v2);
            normal = c2 > 0 ? rl.addScaledVector(v2, (-2 / c2) * v2.dot(rl)) : rl;
          }
          tangent = next;
        }
        normals.push(normal.clone().addScaledVector(tangent, -normal.dot(tangent)).normalize());
      }
      const row = p * 4 * SAMPLES * 4, side = end > 0 ? 0 : 2 * SAMPLES;
      for (let k = 0; k < SAMPLES; k += 1) {
        const o4 = row + 4 * (side + 2 * k);
        this.spineData.set([places[k].x, places[k].y, places[k].z, this.at[k], normals[k].x, normals[k].y, normals[k].z, 0], o4);
        this.kept.set([places[k].x, places[k].y, places[k].z], (p * 2 + (end > 0 ? 0 : 1)) * SAMPLES * 3 + 3 * k);
        this.keptNormals.set([normals[k].x, normals[k].y, normals[k].z], (p * 2 + (end > 0 ? 0 : 1)) * SAMPLES * 3 + 3 * k);
      }
    }
    this.spines.needsUpdate = true;
  }

  /** Part p's centreline the same as part `from`'s (a thread of the same capsule, foot and way out). */
  copySpine(from, p) {
    const width = 4 * SAMPLES * 4, keep = 2 * SAMPLES * 3;
    this.spineData.copyWithin(p * width, from * width, from * width + width);
    this.kept.copyWithin(p * keep, from * keep, from * keep + keep);
    this.keptNormals.copyWithin(p * keep, from * keep, from * keep + keep);
    this.spines.needsUpdate = true;
  }

  /**
   * The point of part p's thread at a length `s` along it as it is drawn at the frame last written (its row of the state),
   * in its foot's frame, into `out` (a Vector3): the shader's own rule (spForm), on the processor, its tube's width left
   * out. For a press, and for a check. Nothing is made but the vectors, once.
   */
  pointAt(p, s, out) {
    const d = this.stateData, o = p * STATE, turn = d[o], w = d[o + 1], end = d[o + 2], start = d[o + 3];
    const v = (this.vectors ??= Array.from({ length: 7 }, () => new T.Vector3())), [c, t, n, bn, a, b, m] = v;
    const h = Math.max(this.hook, 1e-12), u = s <= h ? Math.min(1, Math.max(0, s / h)) * HOOK_SAMPLES : HOOK_SAMPLES + Math.min(1, Math.max(0, (s - h) / Math.max(this.length - h, 1e-12))) * (SAMPLES - 1 - HOOK_SAMPLES);
    const i = Math.min(Math.floor(u), SAMPLES - 2), f = u - i, base = (p * 2 + (end > 0 ? 0 : 1)) * SAMPLES * 3 + 3 * i;
    a.fromArray(this.kept, base);
    b.fromArray(this.kept, base + 3);
    c.set(0, s, 0).lerp(m.copy(a).lerp(b, f), w);
    t.copy(b).sub(a);
    if (t.lengthSq() > 0) t.normalize();
    else t.set(0, 1, 0);
    t.set((1 - w) * 0 + w * t.x, (1 - w) * 1 + w * t.y, w * t.z).normalize();
    a.fromArray(this.keptNormals, base);
    b.fromArray(this.keptNormals, base + 3);
    n.set(0, 0, -1).lerp(a.lerp(b, f), w);
    n.addScaledVector(t, -n.dot(t));
    if (n.lengthSq() > 1e-24) n.normalize();
    else n.crossVectors(t, Math.abs(t.x) < 0.9 ? a.set(1, 0, 0) : a.set(0, 0, 1)).normalize();
    bn.crossVectors(t, n);
    const q = Math.max(0, s - this.hook), k0 = d[o + 4], r0 = d[o + 5], k1 = d[o + 6], r1 = d[o + 7], k2 = d[o + 8], r2 = d[o + 9], f1 = d[o + 10], f2 = Math.max(d[o + 11], f1);
    const phase = turn + k0 * Math.min(q, f1) + k1 * Math.min(Math.max(q - f1, 0), f2 - f1) + k2 * Math.max(q - f2, 0);
    const ease = (edge, k, x) => {
      const e = (FRONT_EASE * 2 * Math.PI) / Math.max(Math.abs(k), 1e-12), y = Math.min(1, Math.max(0, (x - (edge - e)) / (2 * e)));
      return y * y * (3 - 2 * y);
    };
    const r = (r0 + (r1 - r0) * ease(f1, k1, q)) * (1 - ease(f2, k2, q)) + r2 * ease(f2, k2, q);
    const open = s < this.hook ? 0 : Math.min(1, Math.max(0, q / Math.max((0.5 * 2 * Math.PI) / Math.max(Math.abs(k0), 1e-12), 1e-12)));
    out.copy(c).addScaledVector(n, r * open * Math.cos(phase)).addScaledVector(bn, r * open * Math.sin(phase));
    out.y += start;
    return out;
  }

  /**
   * How near a ray (in part p's foot's frame) comes to part p's thread as it is drawn now, and where along the ray:
   * { distance, t }, its helix walked at the points its line is drawn with (pointAt). For a press: among the threads whose
   * rooms a ray meets, the one drawn nearest it is what was pressed.
   */
  nearest(p, origin, direction) {
    const found = (this.found ??= { distance: Infinity, t: Infinity }), lengths = (this.lengths ??= lengthsOf(this.hook, this.length, this.tightest));
    const a = (this.walkA ??= new T.Vector3()), b = (this.walkB ??= new T.Vector3());
    found.distance = found.t = Infinity;
    this.pointAt(p, 0, a);
    for (let k = 1; k < lengths.length; k += 1) {
      this.pointAt(p, lengths[k], b);
      const t = rayToSegment(origin, direction, a.x, a.y, a.z, b.x, b.y, b.z, Infinity, found);
      if (t !== Infinity && found.near < found.distance) (found.distance = found.near), (found.t = t);
      a.copy(b);
    }
    return found;
  }

  /**
   * Part p's state for the frame: its turn (the part's own recorded angle about its axis, modulo a turn), its weight in the
   * bundle and the bundle's end, the drawing's start along +y (where the machine at its foot ends, else 0), the three forms
   * from the foot out and the two fronts between them (`state`, filament_forms.js), and how much of its swept room shows.
   */
  write(p, turn, weight, end, start, state, sheath) {
    const data = this.stateData, o = p * STATE, forms = this.filament.forms;
    const f0 = forms[state.forms[0]], f1 = forms[state.forms[1]], f2 = forms[state.forms[2]];
    data[o] = turn;
    data[o + 1] = weight;
    data[o + 2] = end;
    data[o + 3] = start;
    data[o + 4] = f0.kappa;
    data[o + 5] = f0.radius;
    data[o + 6] = f1.kappa;
    data[o + 7] = f1.radius;
    data[o + 8] = f2.kappa;
    data[o + 9] = f2.radius;
    data[o + 10] = state.fronts[0];
    data[o + 11] = state.fronts[1];
    data[o + 12] = sheath;
    data[o + 13] = Math.max(f0.radius, f1.radius, f2.radius);
  }

  upload() {
    this.states.needsUpdate = true;
  }

  /** Move a material's vertices onto the threads (or, with `sheath`, onto the room each turns in); the rest of its hooks kept. */
  formed(material, { sheath = false, part = null } = {}) {
    const own = (name) => (Object.prototype.hasOwnProperty.call(material, name) ? material[name] : null);
    const before = own("onBeforeCompile"), key = own("customProgramCacheKey")?.call(material) ?? "";
    const uniforms = part === null ? (sheath ? this.sheathUniforms : this.uniforms) : { ...this.uniforms, uSpOnePart: { value: part } };
    material.onBeforeCompile = (shader, renderer) => {
      before?.call(material, shader, renderer);
      Object.assign(shader.uniforms, uniforms);
      shader.vertexShader = this.vertex(shader.vertexShader);
    };
    material.customProgramCacheKey = () => `${key}|cells-thread-forms${sheath ? "-sheath" : ""}`;
    material.needsUpdate = true;
    return material;
  }

  /** A vertex shader's text with the thread's form put in (each chunk's include kept, for the hooks that follow). */
  vertex(text) {
    return text
      .replace("#include <common>", `#include <common>\n${FORM_COMMON}`)
      .replace("#include <beginnormal_vertex>", "spForm();\n#include <beginnormal_vertex>\nobjectNormal = spN;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nif (!spDone) spForm();\ntransformed = spP;");
  }

  /**
   * The vertex shader of the outline's hull of one thread in its forms (src/lenses/spatial_outline.js): `project` is the
   * outline's own text that pushes a point out along its normal on the screen (`spOut`); the part is the uniform
   * `uSpOnePart`, and the hull's one instance stands by its foot's frame.
   */
  hullVertex(project) {
    return `${project}\n${FORM_COMMON}\nvoid main() {\n  spForm();\n  vec3 p = spP, n = spN;\n#ifdef USE_INSTANCING\n  p = (instanceMatrix * vec4(p, 1.0)).xyz;\n  n = mat3(instanceMatrix) * n;\n#endif\n  gl_Position = spOut(p, n);\n}`;
  }

  /** The thread as a line, one point at each length along it: an instance a part (`aSpPart`), placed by `rows`. */
  lineGeometry() {
    const lengths = lengthsOf(this.hook, this.length, this.tightest), n = lengths.length, geometry = new T.InstancedBufferGeometry();
    geometry.setAttribute("position", new T.BufferAttribute(Float32Array.from(lengths.flatMap((s) => [0, s, 0])), 3));
    geometry.setAttribute("aSpS", new T.BufferAttribute(Float32Array.from(lengths), 1));
    geometry.setAttribute("aSpA", new T.BufferAttribute(new Float32Array(2 * n), 2));
    geometry.instanceCount = this.count;
    return geometry;
  }

  /** The thread as a tube: rings of `around` at each length, twice as close as the line's points. Its own straight places stand in `position` (for bounds). */
  tubeGeometry(around = 6) {
    const lengths = lengthsOf(this.hook, this.length, this.tightest, true), n = lengths.length, ring = around + 1;
    const position = new Float32Array(3 * n * ring), s = new Float32Array(n * ring), a = new Float32Array(2 * n * ring), normal = new Float32Array(3 * n * ring), index = [];
    for (let k = 0; k < n; k += 1) {
      for (let j = 0; j < ring; j += 1) {
        const angle = (2 * Math.PI * j) / around, v = k * ring + j, c = Math.cos(angle), d = Math.sin(angle);
        position.set([this.radius * d, lengths[k], this.radius * c], 3 * v);
        normal.set([d, 0, c], 3 * v);
        s[v] = lengths[k];
        a.set([c, d], 2 * v);
        if (k + 1 < n && j < around) index.push(v, v + ring, v + 1, v + 1, v + ring, v + ring + 1);
      }
    }
    const geometry = new T.BufferGeometry();
    geometry.setAttribute("position", new T.BufferAttribute(position, 3));
    geometry.setAttribute("normal", new T.BufferAttribute(normal, 3));
    geometry.setAttribute("aSpS", new T.BufferAttribute(s, 1));
    geometry.setAttribute("aSpA", new T.BufferAttribute(a, 2));
    geometry.setIndex(index);
    return geometry;
  }

  /**
   * Where a ray (in part p's foot's frame, `origin` and `direction`) first meets the room part p's helix turns in, about
   * its centreline as drawn now (its weight in the bundle `weight`, the bundle's `end`, begun at `start` along +y): the
   * ray's t, or Infinity. `room` is the room's radius: the widest of its forms' helices and the thread's own.
   */
  raycast(p, origin, direction, weight, end, start, room) {
    const kept = this.kept, base = (p * 2 + (end > 0 ? 0 : 1)) * SAMPLES * 3;
    let best = Infinity, ax = 0, ay = start, az = 0;
    for (let k = 1; k < SAMPLES; k += 1) {
      const s = this.at[k], o = base + 3 * k;
      const bx = (1 - weight) * 0 + weight * kept[o], by = (1 - weight) * s + weight * kept[o + 1] + start, bz = weight * kept[o + 2];
      const t = rayToSegment(origin, direction, ax, ay, az, bx, by, bz, room);
      if (t < best) best = t;
      (ax = bx), (ay = by), (az = bz);
    }
    return best;
  }

  dispose() {
    this.spines.dispose();
    this.states.dispose();
  }
}

/**
 * Where a ray (o + t d, t >= 0) comes within `r` of a segment from a to b, at its nearest approach: its t, or Infinity;
 * how near it comes put in `into.near` where given.
 */
function rayToSegment(o, d, ax, ay, az, bx, by, bz, r, into = null) {
  const ux = bx - ax, uy = by - ay, uz = bz - az, wx = o.x - ax, wy = o.y - ay, wz = o.z - az;
  const a = d.x * d.x + d.y * d.y + d.z * d.z, b = d.x * ux + d.y * uy + d.z * uz, c = ux * ux + uy * uy + uz * uz, e = d.x * wx + d.y * wy + d.z * wz, f = ux * wx + uy * wy + uz * wz;
  const under = a * c - b * b;
  let s = under > 1e-18 ? (a * f - b * e) / under : 0;
  s = Math.max(0, Math.min(1, s));
  let t = (b * s - e) / a;
  if (t < 0) t = 0;
  const px = o.x + t * d.x - (ax + s * ux), py = o.y + t * d.y - (ay + s * uy), pz = o.z + t * d.z - (az + s * uz), near = px * px + py * py + pz * pz;
  if (into) into.near = Math.sqrt(near);
  return near <= r * r ? t : Infinity;
}
