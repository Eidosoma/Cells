// The browser check's rows of reads that never hold the bodies (tools/check_spatial.mjs, which runs them on the card
// with the packages it serves; docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 18.9): bodies in a medium drawn by
// their models, at 32 bodies and at 256 where the check serves a package of them, with the medium's field shown and its
// rows made slow to read. Every frame of play places every body from its own rows, read at once; the field shows the
// picture drawn last, said with its time, or the look of loading; nothing waits for it. The rows of a field given on a
// grid that hold the same, pixel by pixel, are "grids: 16." (tools/lib/spatial_grid_rows.mjs).

const MODEL = "rod-bacterium.ecoli";

/**
 * Run the rows. `t` is what the check gives: { page, evaluate, check, until, atRest, picture, base, VIEWER }; `named`
 * the packages: `medium` (bodies-in-medium, 32 bodies), `many` (bodies-in-medium at 256 bodies, or null where the check
 * serves none: its row says it is skipped); `sizes`, the sizes whose rows are run (the check's parts run the rows at 256
 * bodies in a part of their own: tools/lib/spatial_parts.mjs).
 */
export async function readsRows(t, { medium, many = null, sizes = [32, 256] }) {
  const { page, evaluate, check, until, atRest, picture, base, VIEWER } = t;
  const LENS = `${VIEWER}.current`;
  const open = async (query) => {
    await page("Page.navigate", { url: `${base}?lens=experiments&still=1&${query}` });
    await until(`Boolean(${VIEWER} && ${VIEWER}.current)`, 60000);
    await until(`${LENS}.id === "spatial" && (${LENS}.built || ${LENS}.failed)`, 60000);
    await atRest();
  };
  // The viewer's own opening (the package's hints are other rows'), drawn by the model, the medium's level shown as a slice.
  const address = (name) => `opening=viewer&package=${name}&body=${MODEL}&field=level&time=0.25`;
  /**
   * The field's own row files let go and made slow (the store's hook holds each 1.5 s once read), then `frames` frames of
   * play at a quarter of the run's speed: for each frame, the time placed, whether the lens waited, whether the field was
   * being read and what it showed, and how many bodies' frames the scene placed from rows read (the reader's `framesAt`'s
   * own `valid`, for each body bound to the model).
   */
  const slowPlay = (frames) =>
    evaluate(`(async () => {
      const lens = ${LENS}, arm = lens.arms[0], run = arm.run, scene = arm.scene, guest = scene.field, source = guest.source, frame = () => new Promise((done) => requestAnimationFrame(done));
      // The field's own row files (none a body's rows are in), let go: each is read again, slowly, as play needs it.
      const files = new Set(), bodies = new Set();
      for (const time of run.fieldTimes?.("level")?.times ?? [0, 0.25, 0.5, 0.75, 1]) {
        const need = run.fieldNeeds("level", time, { side: "at", level: 0, box: null });
        if (need.status === "grid") for (const name of need.resources) files.add(name);
        for (const id of run.tracks.keys()) run.touch(id, time, "at", bodies, bodies);
      }
      for (const name of bodies) files.delete(name);
      for (const name of files) run.store.release(name);
      run.store.delay = (name) => (files.has(name) ? new Promise((done) => setTimeout(done, 1500)) : null);
      const model = scene.body.model, place = scene.place, out = [];
      let placings = 0;
      scene.place = function (...args) { placings += 1; return place.apply(this, args); };
      lens.player.speed = 0.25;
      lens.player.play();
      for (let k = 0; k < ${frames}; k += 1) {
        await frame();
        const valid = scene.frameRead?.valid, index = scene.frameIndex;
        const placed = valid && index ? model.bindings.filter((binding) => valid[index.get(binding.body.frame)] === 1).length : 0;
        out.push({ shown: lens.shown.time, waiting: Boolean(lens.waiting), reading: Boolean(source.reading), field: source.state.stale ? "stale" : source.state.status, placed });
      }
      lens.player.pause();
      scene.place = place;
      run.store.delay = null;
      return { bodies: model.bodies, files: files.size, placings, frames: out };
    })()`);
  const heldNot = (found, frames) => {
    const reading = found.frames.filter((one) => one.reading), shown = new Set(found.frames.map((one) => one.shown));
    return found.files > 0 && found.placings >= frames * 0.75 && shown.size >= frames * 0.75 && reading.length >= frames / 4 && found.frames.every((one) => !one.waiting && one.placed === found.bodies) && reading.every((one) => one.field === "stale" || one.field === "loading");
  };
  const heldPlant = `(() => { const lens = ${LENS}; lens.realShow = lens.show; lens.show = function (jumped) { if (this.arms.some((arm) => arm.scene?.field?.source.reading)) { this.waiting = true; return; } return this.realShow.call(this, jumped); }; return true; })()`;

  for (const [name, n] of [[medium, 32], [many, 256]].filter(([, n]) => sizes.includes(n))) {
    if (!name) {
      console.log(`  skipped: reads: at ${n} bodies, the check serves no package of ${n} bodies (it is given one by CELLS_MEDIUM_256)`);
      continue;
    }
    const frames = n === 32 ? 40 : 24;
    await open(address(name));
    const found = await slowPlay(frames);
    await atRest();
    check(`reads: ${n} bodies drawn by their models, the medium's level shown and its rows made slow to read: ${frames} frames of play place every body from its own rows at each (three in four of them at times apart), none held for the field, while the field shows the picture drawn last or the look of loading`, found.bodies === n && heldNot(found, frames), JSON.stringify({ bodies: found.bodies, files: found.files, placings: found.placings, frames: found.frames.filter((_, k) => k % 6 === 0) }));
    if (n === 32) {
      await picture("spatial-reads-medium");
      await open(address(name));
      await evaluate(heldPlant);
      const failed = !heldNot(await slowPlay(frames), frames);
      await open(address(name));
      const again = heldNot(await slowPlay(frames), frames);
      check("reads: a planted fault is caught: the bodies held while the field's rows are read", failed && again, JSON.stringify({ failedWithTheFault: failed, heldAgain: again }));
    }
  }
}
