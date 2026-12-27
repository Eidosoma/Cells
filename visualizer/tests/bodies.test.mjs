// The figures of organs and bodies (src/lenses/body_*.js): their ready-made shapes, from a species' forms to what a page reads.
//
// The shapes are made here of forms of the test's own (a ball with a ball in it, a blade with a vein, a tube), in a second or so.

import assert from "node:assert/strict";
import { mkdtemp, mkdir, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { bodyFile, bodyFiles, bodyKey, packBody, readWhole } from "../tools/lib/body_files.mjs";
import { bodyPath, fetchBody, grainOf, heightRound, readBody } from "../src/lenses/body_file.js";
import { Waits } from "../src/core/waits.js";

const FORMS = {
  format: "cells.visualizer.body@0", note: "A test's own.", unit_um: 100, within: true, tissue_on: { x: 0, z: 0, on: "body" },
  skins: [
    { name: "body", kind: "skin", of: "body", cells: 44, forms: [{ ball: { at: [0, 0, 0], size: [20, 10, 12] } }] },
    { name: "heart", kind: "organ", of: "organ", cells: 26, forms: [{ ball: { at: [2, -1, 0], size: [4, 3, 3] } }] },
  ],
  blades: [{ name: "ear", kind: "blade", of: "body", mirror: true, middle: [[14, 8, 6, 1], [18, 9, 9, 3], [22, 9.5, 12, 0.3]], up: [0, 1, 0], thick: 0.4 }],
  tubes: [{ name: "vessel", kind: "tube", of: "organ", paths: [{ points: [[2, 1, 0, 0.6], [3, 4, 0, 0.5], [5, 6, 0, 0.4]] }] }],
  veins: [{ path: [[0.06, 0], [0.9, 0]], r: 0.05 }], vein_high: 0.1,
};
const quiet = () => {};
async function folder() {
  const own = await mkdtemp(path.join(process.env.TMPDIR || tmpdir(), "bodies-")), bodiesDir = path.join(own, "forms"), madeDir = path.join(own, "made");
  await mkdir(bodiesDir);
  await writeFile(path.join(bodiesDir, "thing.json"), JSON.stringify(FORMS));
  return { own, bodiesDir, madeDir, done: () => rm(own, { recursive: true, force: true }) };
}
const facingOf = ({ normal }, i) => [normal[4 * i], normal[4 * i + 1], normal[4 * i + 2]].map((v) => v / 32767);

test("a figure's file holds its surfaces, a coarse body to press, the place under the sheet and the veins, and reads back as they were made", () => {
  const bytes = packBody(FORMS, "thing", "standard"), figure = readWhole(bytes), of = (kind) => figure.pieces.find((piece) => piece.kind === kind);
  assert.deepEqual(figure.pieces.map(({ kind, of }) => `${kind} ${of}`), ["skin body", "organ organ", "blade body", "tube organ"]);
  assert.deepEqual([figure.name, figure.grain, figure.unit_um, figure.within], ["thing", "standard", 100, true]);
  for (const piece of [...figure.pieces, ...figure.press]) {
    assert.equal(piece.position.length, 3 * piece.vertices);
    assert.ok(piece.index.length === 3 * piece.triangles && piece.index.every((corner) => corner < piece.vertices), "every corner is one of its points");
  }
  // On an ellipsoid each point lies on it and faces out of it.
  const { position, vertices } = of("skin");
  for (let i = 0; i < vertices; i++) {
    const p = [0, 1, 2].map((k) => position[3 * i + k]), out = [p[0] / 400, p[1] / 100, p[2] / 144], long = Math.hypot(...out), off = Math.abs(Math.hypot(p[0] / 20, p[1] / 10, p[2] / 12) - 1);
    assert.ok(off < 0.02, `a point is off its form by ${off}`);
    assert.ok(facingOf(of("skin"), i).reduce((sum, v, k) => sum + (v * out[k]) / long, 0) > 0.985, "it faces out");
  }
  // The sheet lies on the skin as it is drawn, at the top of the ball; the skin falls away round it.
  assert.ok(Math.abs(figure.tissue_on.y - 10) < 0.1);
  assert.ok(Math.abs(heightRound(figure, 2, 0) - (10 * Math.sqrt(1 - 4 / 400) - 10)) < 0.1 && heightRound(figure, 0, 1) === 0, "its height round the place");
  assert.ok(of("blade").along.some((v) => v > 65000) && of("skin").along === undefined, "a blade says where along and across it a point lies");
  assert.ok(figure.veins.data.length === figure.veins.wide * figure.veins.high && figure.veins.data.some((v) => v > 200));
  assert.deepEqual(figure.press.map((one) => one.of), ["organ", "body"]);
  assert.ok(figure.press.every((one) => one.triangles < 3000 && one.normal === undefined));
  assert.ok(packBody(FORMS, "thing", "fine").length > bytes.length, "the fine grain has more");
  // Not a file of ours, or not all of one: said, never drawn.
  const read = (buffer) => { for (const list = readBody(buffer); !list.next().done; ); }, whole = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length);
  assert.throws(() => read(new TextEncoder().encode("<!doctype html><title>404</title>").buffer), /no figure of a body/);
  assert.throws(() => read(whole.slice(0, whole.byteLength - 40)), /not whole/);
});

test("a figure's file is made when it is first asked for, once, and kept by what it is made of; a page asks for it only where its files block names it", async () => {
  const { bodiesDir, madeDir, done } = await folder();
  try {
    const at = { bodiesDir, madeDir }, [one, other] = await Promise.all([bodyFile("thing", "standard", at), bodyFile("thing", "standard", at)]), key = await bodyKey("thing", "standard", at);
    assert.equal(one, other);
    assert.equal(one, path.join(madeDir, key, "thing.standard.bin"));
    assert.deepEqual(await readdir(path.join(madeDir, key)), ["thing.standard.bin"], "nothing is left beside it");
    // Served from there as the page asks for it, told to the register of waits.
    const { createServer } = await import("../tools/serve.mjs"), server = createServer({ log: quiet, bodies: at });
    await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
    const page = { getElementById: () => ({ getAttribute: () => "application/json", textContent: JSON.stringify({ format: "cells.visualizer.files@1", store: "/made/", files: { "bodies/thing.standard.bin": key } }) }) };
    try {
      const register = new Waits({ now: () => 0 }), job = register.begin("a body", { ahead: true }), asked = bodyPath("thing", "standard", page);
      assert.deepEqual([asked, bodyPath("thing", "fine", page), bodyPath("other", "standard", page), bodyPath("thing", "standard", { getElementById: () => null })], ["bodies/thing.standard.bin", null, null, null]);
      const fetcher = (address) => fetch(`http://127.0.0.1:${server.address().port}${address}`), got = await fetchBody(asked, job, { root: page, fetcher });
      assert.deepEqual(Buffer.from(got), await readFile(one));
      assert.equal((await fetcher(`/made/${"0".repeat(32)}/thing.standard.bin`)).status, 404, "an address that is not this file's");
    } finally {
      server.close();
    }
    // Other forms: another file. A file of forms that cannot be made is said, and leaves nothing.
    await writeFile(path.join(bodiesDir, "thing.json"), JSON.stringify({ ...FORMS, unit_um: 1 }));
    assert.notEqual(await bodyKey("thing", "standard", at), key);
    await writeFile(path.join(bodiesDir, "thing.json"), "{}");
    const { files, problems } = await bodyFiles(at);
    assert.ok(!files.length && problems.length === 2 && /bodies\/thing\.standard\.bin: a figure's shape was not made/.test(problems.join()), problems.join());
  } finally {
    await done();
  }
  assert.deepEqual(["standard", "high", "film"].map(grainOf), ["standard", "fine", "fine"]);
});
