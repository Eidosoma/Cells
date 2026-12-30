// A net whose points move, blended on the card. Each key moment is a buffer of its own there; before a picture, one run over the points lays the moment asked for,
// four keys weighed, into plain buffers of places, facings and marks (WebGL2's transform feedback). To everything that draws it after that it is a mesh like any
// other: glass, shadows, contact shade and what is told by status need know nothing of it. The processor touches no point.
//
// The net is one half of a mirrored animal: its other half is laid by the same run, turned over. The body may also bend to one side, as one that swims does.

import * as THREE from "../three.js";
import { STRIDE } from "./life_file.js";

const VERTEX = /* glsl */ `#version 300 es
precision highp float;
in vec3 p0, p1, p2, p3; in vec2 f0, f1, f2, f3; in vec4 m0, m1, m2, m3;
uniform vec4 uKeys; uniform float uStep, uSide; uniform vec4 uSwim; // uSwim: how far, how many waves to a length, where in the beat, where along it starts
out vec3 place, facing; out vec4 marks;
vec3 unfold(vec2 e) { vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y)); if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x < 0.0 ? -1.0 : 1.0, n.y < 0.0 ? -1.0 : 1.0); return normalize(n); }
void main() {
  vec3 p = (p0 * uKeys.x + p1 * uKeys.y + p2 * uKeys.z + p3 * uKeys.w) * uStep;
  vec3 n = unfold(f0) * uKeys.x + unfold(f1) * uKeys.y + unfold(f2) * uKeys.z + unfold(f3) * uKeys.w;
  p.z *= uSide; n.z *= uSide;
  if (uSwim.x > 0.0) {
    float s = max(0.0, p.x - uSwim.w), much = uSwim.x * s * s, turn = uSwim.y * p.x - uSwim.z, bend = 2.0 * uSwim.x * s * sin(turn) + much * uSwim.y * cos(turn), l = 1.0 / sqrt(1.0 + bend * bend);
    vec2 along = vec2(l, bend * l), over = vec2(-bend * l, l);
    p = vec3(p.x, p.y, 0.0) + vec3(over.x * p.z, 0.0, much * sin(turn) + over.y * p.z);
    n = vec3(along.x * n.x + over.x * n.z, n.y, along.y * n.x + over.y * n.z);
  }
  place = p; facing = normalize(n); marks = clamp(m0 * uKeys.x + m1 * uKeys.y + m2 * uKeys.z + m3 * uKeys.w, 0.0, 1.0);
}`;
const FRAGMENT = "#version 300 es\nprecision highp float; out vec4 none; void main() { none = vec4(0.0); }";

/** What each of the four keys round a moment counts for: a curve through them all, whose speed does not jump at a key. */
export function weightsAt(times, s) {
  const n = times.length, i = Math.max(0, Math.min(n - 2, times.findLastIndex((t) => t <= s))), a = Math.max(0, i - 1), d = Math.min(n - 1, i + 2), h = times[i + 1] - times[i], t = Math.max(0, Math.min(1, (s - times[i]) / h)), t2 = t * t, t3 = t2 * t;
  const w = [0, 2 * t3 - 3 * t2 + 1, 3 * t2 - 2 * t3, 0], from = (t3 - 2 * t2 + t) * h, to = (t3 - t2) * h, slope = (at, much) => {
    // The speed at a key is that from the one before it to the one after; at the ends the animal rests.
    if (at <= 0 || at >= n - 1) return;
    const wide = times[at + 1] - times[at - 1], put = (k, v) => (w[k - i + 1] += v);
    put(at + 1, much / wide); put(at - 1, -much / wide);
  };
  slope(i, from); slope(i + 1, to);
  return { keys: [a, i, i + 1, d], weights: w };
}

export class Morph {
  /** `points`: how many are kept; the pictures have twice as many. `step`: of a place, in the forms' units. */
  constructor(renderer, { points, step }) {
    const gl = renderer.getContext();
    Object.assign(this, { renderer, gl, points, step, keys: [], at: null });
    this.program = this.build(gl);
    this.places = Object.fromEntries(["uKeys", "uStep", "uSide", "uSwim"].map((name) => [name, gl.getUniformLocation(this.program, name)]));
    this.inputs = [0, 1, 2, 3].map((k) => ["p", "f", "m"].map((name) => gl.getAttribLocation(this.program, `${name}${k}`)));
    this.reading = gl.createVertexArray();
    this.writing = gl.createTransformFeedback();
    const buffer = (size) => { const own = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, own); gl.bufferData(gl.ARRAY_BUFFER, size, gl.DYNAMIC_COPY); return own; };
    this.kept(() => {
      this.out = [12, 12, 16].map((size) => ({ size, buffer: buffer(size * 2 * points) }));
    });
    const [place, facing, marks] = this.out;
    this.attributes = { position: new THREE.GLBufferAttribute(place.buffer, gl.FLOAT, 3, 4, 2 * points), normal: new THREE.GLBufferAttribute(facing.buffer, gl.FLOAT, 3, 4, 2 * points), marks: new THREE.GLBufferAttribute(marks.buffer, gl.FLOAT, 4, 4, 2 * points) };
  }

  build(gl) {
    const program = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) { const shader = gl.createShader(kind); gl.shaderSource(shader, text); gl.compileShader(shader); gl.attachShader(program, shader); }
    gl.transformFeedbackVaryings(program, ["place", "facing", "marks"], gl.SEPARATE_ATTRIBS);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(`a life's blend: ${gl.getProgramInfoLog(program)}`);
    return program;
  }

  /** Work done on the card's own state, which is then put back as three.js has it in mind. */
  kept(work) {
    const { gl } = this, program = gl.getParameter(gl.CURRENT_PROGRAM), array = gl.getParameter(gl.VERTEX_ARRAY_BINDING), buffer = gl.getParameter(gl.ARRAY_BUFFER_BINDING);
    gl.bindVertexArray(null);
    work();
    gl.bindVertexArray(array); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.useProgram(program);
  }

  /** A key's points, as the file's reader gives them (life_file.js), sent to the card. */
  key(k, bytes) {
    const { gl } = this;
    this.kept(() => { const own = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, own); gl.bufferData(gl.ARRAY_BUFFER, bytes, gl.STATIC_DRAW); this.keys[k] = own; });
  }

  /** The moment laid out: `keys` four of them, `weights` what each counts for; `swim`: how it bends. False where one is not there yet. */
  lay({ keys, weights }, swim = null) {
    const { gl, points, places } = this;
    if (keys.some((k) => !this.keys[k])) return false;
    const now = [...keys, ...weights, ...(swim ?? [])].join();
    if (now === this.at) return true;
    this.at = now;
    this.kept(() => {
      gl.useProgram(this.program);
      gl.uniform4f(places.uKeys, ...weights);
      gl.uniform1f(places.uStep, this.step * 32767);
      gl.uniform4f(places.uSwim, ...(swim ?? [0, 0, 0, 0]));
      gl.bindVertexArray(this.reading);
      keys.forEach((key, k) => {
        const [p, f, m] = this.inputs[k];
        gl.bindBuffer(gl.ARRAY_BUFFER, this.keys[key]);
        for (const [at, size, type, from] of [[p, 3, gl.SHORT, 0], [f, 2, gl.SHORT, 8], [m, 4, gl.UNSIGNED_BYTE, 12]]) if (at >= 0) { gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, size, type, true, STRIDE, from); }
      });
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, this.writing);
      gl.enable(gl.RASTERIZER_DISCARD);
      for (const [half, side] of [[0, 1], [1, -1]]) {
        this.out.forEach(({ buffer, size }, i) => gl.bindBufferRange(gl.TRANSFORM_FEEDBACK_BUFFER, i, buffer, half * size * points, size * points));
        gl.uniform1f(places.uSide, side);
        gl.beginTransformFeedback(gl.POINTS);
        gl.drawArrays(gl.POINTS, 0, points);
        gl.endTransformFeedback();
      }
      gl.disable(gl.RASTERIZER_DISCARD);
      this.out.forEach((_, i) => gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, i, null));
      gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null);
    });
    return true;
  }

  /** The points of the moment laid out, read back: for the checks alone. */
  read() {
    const { gl, points } = this, out = [new Float32Array(6 * points), new Float32Array(6 * points), new Float32Array(8 * points)];
    this.kept(() => this.out.forEach(({ buffer }, i) => { gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.getBufferSubData(gl.ARRAY_BUFFER, 0, out[i]); }));
    return out;
  }

  dispose() {
    const { gl } = this;
    for (const own of [...this.keys, ...this.out.map(({ buffer }) => buffer)]) if (own) gl.deleteBuffer(own);
    gl.deleteProgram(this.program); gl.deleteVertexArray(this.reading); gl.deleteTransformFeedback(this.writing);
  }
}
