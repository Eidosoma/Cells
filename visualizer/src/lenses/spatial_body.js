// A run's body drawn with one of the viewer's body models, in the spatial replay's view (src/lenses/spatial.js;
// docs/spatial_replay_v2/DECISIONS.md, decision 15; docs/spatial_replay_v2/VIEWER_AND_PACKAGER.md, section 9).
//
//   BodyChoice   the lens's one: which model the visitor chose under "Drawn as" (none: the run's own recorded
//                shapes), which models fit the runs shown and why another does not, and each arm's BodyScene, kept
//                for as long as its run is shown, so that a change of colour or of scale builds no model again
//   BodyScene    one arm's: a model (src/bodies/) built for a run and bound to it (src/bodies/binding.js), placed at
//                each frame from the package's reader: the body by its frame, each turning part by its own, which
//                the recorded phase turns. A part whose mount the run declares an illustration keeps that turn, and
//                stands where the model put its foot on the body (BodyModel.moveFoot), not on the schematic mount
//   the words    what the picture, the legend and a part's panel say of a model drawn (BodyChoice.names, bodyLegend,
//                BodyChoice.wordsOf)
//
// What stays the view's own and is never a model's: the rule for a part that turns too fast to be followed (the
// lens's sharpness and SweptBody, src/lenses/spatial_swept.js: a model only says what its part sweeps); which
// quantity colours which place, on which scale (src/lenses/spatial_colour.js); and the marks that say what is the
// run's and what is an illustration (schema/QUANTITY_LAYERS.md, rules 6 and 11).
//
// What a frame costs here, for a body with n turning parts: n + 1 frames read from the package's reader, n states
// (or one value, or n, of the quantity that colours a place), n + 1 matrices composed by the model, one vector turned
// with the body for each foot the model placed itself, and n swept forms placed while their parts turn fast. Nothing
// is made at a frame but what the reader itself returns.

import * as T from "../three.js";
import { bindByConvention, placeOf } from "../bodies/binding.js";
import { bodyChoices } from "../bodies/registry.js";
import { finishMaterial, ringSpacing, setTheme } from "./spatial_finish.js";
import { scaleOf } from "./spatial_colour.js";
import { entityId } from "./spatial_ids.js";
import { SweptBody } from "./spatial_swept.js";

/** How opaque the form a thread sweeps is drawn, as glass: faint, so that the body behind it still reads. */
const SHEATH = 0.3;
/** How near the camera may come while a model is drawn, in the picture's units: near enough for a machine at a part's foot. */
export const MODEL_CLOSEST = 0.03;
/** How far below the top of the screen, in pixels, the picture's words are held while a model is drawn: under the bar and the page's own line. */
const PINNED_AT = 150;
/**
 * On a window narrower than this the picture's words of a model take two lines (spatial_legend.js, .label-model wraps
 * them inside the window), and are held lower by that much more, so that the upper line stays clear of the page's controls.
 */
const WRAPS_UNDER = 664, WRAPPED_LOWER = 30;
/** What the picture, the legend and a panel all say of a model drawn (rule 11). */
export const ILLUSTRATION = "Illustration: not a run";
const NO_SAMPLES = Object.freeze([{ count: 1, low: 0, high: 0, codes: new Set(), note: null }]);
const UP = new T.Vector3(0, 1, 0);

export class BodyScene {
  /**
   * `run` is an opened RunView; `choice` a model and a species' sizes for it (src/bodies/registry.js); `binding` what
   * of the run feeds its ports. `numbers` is the stage's shared set of the resting look (none without a stage).
   */
  constructor(run, choice, binding, { numbers = null, dark = false } = {}) {
    this.run = run;
    this.choice = choice;
    this.binding = binding;
    this.numbers = numbers;
    this.dark = dark;
    // In a replay what moves is the run's: the model's crowd does not jostle and its membrane does not shimmer
    // (schema/QUANTITY_LAYERS.md, rule 12). Light through thin parts and surface grain follow the page's look.
    const still = numbers ? { ...numbers, drift: { value: 0 }, shimmer: { value: 0 } } : null;
    this.model = new choice.model({ params: choice.params, binding, dress: { numbers: still, dark } });
    this.model.pick = (entity) => entityId(run.id, entity);
    this.group = new T.Group();
    this.group.add(this.model.root);
    this.bound = new Set(binding.entities);
    const places = (port) => choice.model.placesOf(port)[0]?.id ?? null;
    this.places = { body: places("body"), turning: places("turning") };
    // What each turning part sweeps, drawn by the view's own rule: made for a scale, when the scene gives one.
    this.swept = binding.turning.map(() => null);
    this.scale = null;
    this.wanted = 0; // the level of detail the screen last asked for
    this.later = null; // given by the view where it can build a level after a frame: (this scene) => void
    // A turning part's recorded state, where the run records one: its tones are a category's, as colour by value gives them.
    this.stateTrack = run.tracks.get(binding.turning.find((part) => part.state)?.state) ?? null;
    this.stateScale = null;
    // What the reader is asked of each bound entity, and the scratch a frame writes into: made here, once.
    this.ask = binding.turning.map((part) => ({ entity: part.entity }));
    this.rgb = [0, 0, 0];
    this.colour = new T.Color();
    this.ghost = new T.Color("#8a94a0");
    this.at = new T.Vector3();
    this.setPalette({ dark });
  }

  /** Whether the model draws an entity of the run in place of its declared shapes. */
  draws(entity) {
    return this.bound.has(entity);
  }

  /** The page's palette, and with it the theme: the model's colours by kind, and the tones of a recorded state. */
  setPalette(palette) {
    this.palette = palette ?? {};
    this.dark = Boolean(this.palette.dark);
    this.ghost.set(this.palette.ghost || "#8a94a0");
    this.model.setPalette(this.palette);
    this.stateScale = this.stateTrack ? scaleOf(this.stateTrack, NO_SAMPLES, { dark: this.dark }) : null;
    for (const swept of this.swept) {
      if (!swept) continue;
      setTheme(swept.solid, this.dark);
      setTheme(swept.clear, this.dark);
    }
  }

  /** Taken into an arm's scene: at the scene's scale, the forms the turning parts sweep are made (anew where the scale changed). */
  attach(scene) {
    if (scene.scale === this.scale) return;
    this.scale = scene.scale;
    this.model.setScale?.(this.scale);
    this.binding.turning.forEach((part, k) => {
      this.dropSwept(k);
      const swept = this.model.sweptOf(k);
      if (!swept) return;
      const loops = swept.loops.map((loop) => loop.map(([r, h]) => [r * this.scale, h * this.scale]));
      const glass = () => Object.assign(finishMaterial("faded", { numbers: this.numbers, vertexColours: true, dark: this.dark }), { opacity: SHEATH });
      const solid = glass(), clear = glass(), mesh = new T.Mesh(new T.BufferGeometry(), solid);
      mesh.visible = false;
      mesh.frustumCulled = false;
      mesh.userData.pick = () => entityId(this.run.id, part.entity);
      // A body of revolution about the package's own axis on the package's own mount, placed and faded as the view's swept forms are.
      this.swept[k] = new SweptBody({ frame_id: part.frame }, k, part.attachment, mesh, UP, 0, { solid, clear, loops, spacing: ringSpacing(swept.thick * this.scale) });
      this.group.add(mesh);
    });
  }

  dropSwept(k) {
    const swept = this.swept[k];
    if (!swept) return;
    swept.mesh.removeFromParent();
    swept.dispose();
    swept.solid.dispose();
    this.swept[k] = null;
  }

  /**
   * The level of detail that fits the screen, judged where the camera is nearest: at the body, or at a turning part's
   * foot. A level whose layers are not built yet is not built in this frame where the view can build it after one
   * (`later`, the BodyChoice's): the frame is drawn with the level the model has, or its first, and no picture waits
   * for a whole cell to be built.
   */
  fit(scene) {
    const model = this.model;
    if (!scene.view || !model.bodyShown) {
      if (model.level === null) model.setLevel(0);
      return false;
    }
    const { bodyAt, partAt, partShown } = model;
    let pixels = scene.pixelsPerUnit(this.at.set(bodyAt[0], bodyAt[1], bodyAt[2]));
    for (let k = 0; k < model.count; k += 1) if (partShown[k]) pixels = Math.max(pixels, scene.pixelsPerUnit(this.at.set(partAt[3 * k], partAt[3 * k + 1], partAt[3 * k + 2])));
    const level = (this.wanted = model.levelFor(pixels * scene.scale));
    if (this.later && !model.has(level)) {
      this.later(this);
      return model.level === null ? model.setLevel(0) : false;
    }
    return model.setLevel(level);
  }

  /**
   * Place the model at a time, about `origin` (a point of the world, in the run's length unit), in `scene` (the arm's
   * ArmScene, whose frames, sharpness and scratch it reads). Each turning part is given its own frame as the reader
   * composes it, the recorded phase and all: nothing is turned here. A part whose foot the model placed itself (its
   * mount is schematic) keeps that turn, and the model moves it to its foot when it applies the frame.
   */
  place(time, side, origin, scene) {
    const { run, model, binding } = this, scale = scene.scale;
    const alive = (entity) => !run.alive || run.alive(entity, time, side);
    const body = alive(binding.body.entity) ? scene.frameOf(binding.body.frame, time, side) : null;
    model.bodyShown = body?.available ? 1 : 0;
    if (model.bodyShown) {
      const p = body.position, q = body.orientation;
      for (let n = 0; n < 3; n += 1) model.bodyAt[n] = (p[n] - origin[n]) * scale;
      for (let n = 0; n < 4; n += 1) model.bodyTurn[n] = q[n];
    }
    for (let k = 0; k < model.count; k += 1) {
      const part = binding.turning[k], frame = model.bodyShown && alive(part.entity) ? scene.frameOf(part.frame, time, side) : null;
      const shown = frame?.available ? 1 : 0;
      model.partShown[k] = shown;
      if (shown) {
        const p = frame.position, q = frame.orientation;
        for (let n = 0; n < 3; n += 1) model.partAt[3 * k + n] = (p[n] - origin[n]) * scale;
        for (let n = 0; n < 4; n += 1) model.partTurn[4 * k + n] = q[n];
      }
      // How sharply the part is drawn is the lens's word for its frame; as it goes, what it sweeps stands in its place.
      const sharp = scene.sharp.get(part.frame) ?? 1, swept = this.swept[k];
      model.showPart(k, swept ? sharp : 1);
      if (!swept) continue;
      swept.show(sharp, shown === 1);
      if (!swept.mesh.visible) continue;
      // Where the part's foot stands on the body: the run's mount, or where the model put the foot of a part whose
      // mount the run declares an illustration (BodyModel.feet). What the part sweeps stands where its thread does.
      const feet = model.feet, mx = feet[3 * k], my = feet[3 * k + 1], mz = feet[3 * k + 2], q = body.orientation, p = body.position;
      // The foot in the picture: the body's frame applied to it, about the origin.
      const tx = 2 * (q[1] * mz - q[2] * my), ty = 2 * (q[2] * mx - q[0] * mz), tz = 2 * (q[0] * my - q[1] * mx);
      this.at.set((mx + q[3] * tx + (q[1] * tz - q[2] * ty) + p[0] - origin[0]) * scale, (my + q[3] * ty + (q[2] * tx - q[0] * tz) + p[1] - origin[1]) * scale, (mz + q[3] * tz + (q[0] * ty - q[1] * tx) + p[2] - origin[2]) * scale);
      swept.place(this.at, q, scale, scene);
    }
    this.paint(time, side, scene);
    model.apply(scale);
    this.fit(scene);
  }

  /** The colour of a value on a scale, as a three.js colour written into the scene's own scratch; null where the value has none. */
  toneOf(scale, found) {
    if (found.value === undefined || scale.at(found.value, this.rgb) === null) return null;
    return this.colour.setRGB(this.rgb[0], this.rgb[1], this.rgb[2], T.SRGBColorSpace);
  }

  /**
   * What colours the model's places at a time. With a quantity chosen ("Colour by"), the place of the port it is
   * recorded for takes its colour, and the rest is faint. With none, each thread takes the tone of its part's recorded
   * state, where the run records one, and everything else wears its own.
   */
  paint(time, side, scene) {
    const { run, model, binding, places } = this, colouring = scene.colouring;
    // The scene's own rule (spatial_colour.js, colourRead): a quantity that lists members colours by the member chosen,
    // and one whose member this run does not list colours nothing here, the model no more than a shape.
    const port = colouring ? ((colouring.memberAt >= 0 ? placeOf(binding, colouring.track) : null) ?? "other") : null;
    model.carry(port);
    if (port === "body" && places.body) model.paint(places.body, 0, this.toneOf(colouring.scale, run.sample(colouring.trackId, time, side, colouring.ask(binding.body.entity))));
    for (let k = 0; k < model.count; k += 1) {
      const part = binding.turning[k];
      let tone; // undefined: the part's own dress
      if (port === "turning") tone = colouring.track.entities?.includes(part.entity) ? this.toneOf(colouring.scale, run.sample(colouring.trackId, time, side, colouring.ask(part.entity))) : undefined;
      else if (!port && part.state && this.stateScale) tone = this.toneOf(this.stateScale, run.sample(part.state, time, side, this.ask[k])) ?? undefined;
      if (places.turning) model.paint(places.turning, k, tone);
      this.swept[k]?.tint(tone === undefined ? this.ghost : tone);
    }
  }

  dispose() {
    for (let k = 0; k < this.swept.length; k += 1) this.dropSwept(k);
    this.group.removeFromParent();
    this.model.dispose();
  }
}

export class BodyChoice {
  /** `view` is the lens; `species` the scene's species (schema/SPECIES.md), from whose entries the models read their sizes. */
  constructor(view, species = []) {
    this.view = view;
    this.species = species ?? [];
    this.id = null; // the model drawn, "<model>.<species>"; null: the run's own recorded shapes
    this.wanted = null; // one asked for before the runs were read (the page's address)
    this.refusal = null; // why the model last asked for is not drawn, in words
    this.scenes = new Map(); // a run -> its BodyScene, for the model drawn
    this.bindings = new Map(); // a run -> its binding by the convention
    this.followed = null; // the part kept in the middle because a model was chosen, and by nobody's own choice
    this.owed = new Set(); // the BodyScenes whose model wants a level of detail it has not built yet
    this.building = null; // what waits to build one: the stage's next frame drawn, then a task of its own
  }

  /** Whether a level of detail is still to be built: the lens is not at rest until it is (its `pending`). */
  get owing() {
    return this.owed.size > 0;
  }

  /**
   * A level of detail a model wants and has not built is built after the frame that first wanted it and not in it,
   * one model at a time, each in a task of its own: that frame is drawn with the level the model had, and the frame
   * after the build with the one it wanted. So a package that opens with a model shows its first picture before a
   * whole cell is built.
   */
  owe(scene) {
    this.owed.add(scene);
    const stage = this.view.stage;
    if (this.building || !stage) return;
    const drawn = () => {
      stage.afterRender.delete(drawn);
      this.building = setTimeout(() => this.build(), 0);
    };
    this.building = drawn;
    stage.afterRender.add(drawn);
    stage.invalidate();
  }

  /** Build the level one owed scene's model wants now, show it, and ask for the frame that draws it. */
  build() {
    this.building = null;
    const scene = this.owed.values().next().value;
    if (!scene) return;
    this.owed.delete(scene);
    scene.model.setLevel(scene.wanted);
    this.view.stage?.invalidate();
    const next = this.owed.values().next().value;
    if (next) this.owe(next);
  }

  /** A run's binding by the convention (src/bodies/binding.js), made once. */
  bindingOf(run) {
    if (!this.bindings.has(run)) this.bindings.set(run, bindByConvention(run));
    return this.bindings.get(run);
  }

  /** Why a choice does not fit the runs shown, in words that name the run, or null where it fits every one. */
  misfit(choice) {
    const arms = this.view.arms;
    for (const arm of arms) {
      const why = choice.model.misfit(this.bindingOf(arm.run), choice.params);
      if (why) return `${arms.length > 1 ? `${arm.label}: ` : ""}${why}`;
    }
    return null;
  }

  /** What "Drawn as" offers beside the run's own shapes: [{ id, label, offered, why }], a model that does not fit listed with the reason. */
  choices() {
    if (!this.view.built || this.view.traced) return [];
    // Runs in which no recorded pose moves anything have no body at all: they are offered no model and none is
    // listed, and their card is as it was before there were models. Every other misfit is listed with its reason.
    if (this.view.arms.every((arm) => this.bindingOf(arm.run).noBody)) return [];
    return this.all().map((choice) => {
      const why = this.misfit(choice);
      return { id: choice.id, label: choice.label, offered: !why, why };
    });
  }

  /** Every model the scene's species give (src/bodies/registry.js), read once. */
  all() {
    return (this.found ??= bodyChoices(this.species));
  }

  /** The choice drawn now, or null. */
  get choice() {
    return this.id ? (this.all().find((choice) => choice.id === this.id) ?? null) : null;
  }

  /**
   * Choose a model by its id, or the run's own shapes (null). A model that is not known, or does not fit the runs
   * shown, is not drawn, and `refusal` says why. Asked before the runs are read, it is taken up once they are
   * (`settle`). Returns whether anything changed.
   */
  choose(id, ready = Boolean(this.view.built)) {
    const view = this.view;
    if (!ready) {
      this.wanted = id;
      return false;
    }
    const before = this.id, said = this.refusal;
    this.refusal = null;
    if (!id) this.id = null;
    else {
      const choice = this.all().find((item) => item.id === id);
      const why = !choice ? `this viewer has no model “${id}” for the species it shows` : this.misfit(choice);
      if (why) this.refusal = `This run cannot be drawn with the model${choice ? ` of ${choice.label}` : ""}: ${why}. It is drawn with its own recorded shapes.`;
      this.id = why ? null : id;
    }
    if (this.id !== before) this.forget();
    this.keepInMiddle();
    return this.id !== before || this.refusal !== said;
  }

  /** The runs shown are read (or others are shown): a model asked for meanwhile is taken up, and one that no longer fits is let go. */
  settle() {
    const wanted = this.wanted ?? this.id;
    this.wanted = null;
    for (const run of [...this.scenes.keys()]) if (!this.view.arms.some((arm) => arm.run === run)) this.drop(run);
    if (wanted && wanted !== this.id) this.id = null;
    if (wanted) this.choose(wanted, true);
  }

  /**
   * A model is to scale, and small on a path many times its length: when one is chosen and no part is kept in the
   * middle, its body is; when the model is let go, a part kept so by this is let go too. A visitor's own choice stays.
   */
  keepInMiddle() {
    const view = this.view, body = this.id ? this.bindingOf(view.arms[0].run).body.entity : null;
    if (body && !view.follow) view.follow = this.followed = body;
    else if (!body && this.followed) {
      if (view.follow === this.followed) view.follow = null;
      this.followed = null;
    }
    if (view.follow !== this.followed) this.followed = null;
  }

  /** An arm's BodyScene for the model drawn, made the first time it is asked for; null where the run's own shapes are drawn. */
  of(arm) {
    const choice = this.choice;
    if (!choice) return null;
    if (!this.scenes.has(arm.run)) {
      const stage = this.view.stage, scene = new BodyScene(arm.run, choice, this.bindingOf(arm.run), { numbers: stage?.numbers ?? null, dark: Boolean(stage?.palette?.dark) });
      scene.setPalette(stage?.palette ?? {});
      if (stage?.afterRender) scene.later = (owing) => this.owe(owing);
      this.scenes.set(arm.run, scene);
    }
    return this.scenes.get(arm.run);
  }

  drop(run) {
    const scene = this.scenes.get(run);
    if (!scene) return;
    this.owed.delete(scene);
    scene.dispose();
    this.scenes.delete(run);
  }

  forget() {
    for (const run of [...this.scenes.keys()]) this.drop(run);
  }

  setPalette(palette) {
    for (const scene of this.scenes.values()) scene.setPalette(palette ?? {});
  }

  /**
   * The picture's units for one of the run's length units: `whole`, fitted to everything the runs' shapes pass
   * through, or, while a model is drawn and a part it draws is kept in the middle, fitted to the model, which then
   * reaches `radius` from the middle of its arm.
   */
  scaleFor(whole, radius) {
    const view = this.view;
    if (!this.id || !view.follow) return whole;
    const reach = Math.max(0, ...view.arms.map((arm) => (this.of(arm)?.draws(view.follow) ? this.of(arm).model.reach : 0)));
    return reach > 0 ? Math.max(whole, radius / reach) : whole;
  }

  /** How near the camera may come, in the picture's units, or null where the view's own bound holds. */
  closest() {
    return this.id ? MODEL_CLOSEST : null;
  }

  /** What the picture says of a model drawn, for as long as it is: that it is an illustration and whose model, over the picture (rule 11). */
  names(labels, anchor) {
    const choice = this.choice;
    if (!choice) return null;
    const note = labels.add({ text: `${ILLUSTRATION} · the body is the viewer's model of ${choice.params.species.label}, moved as the run recorded`, anchor, priority: 975, kind: "note label-region label-model", lift: 34 });
    note.boost = 1000;
    return note;
  }

  /**
   * While a model is drawn the camera may come close, and words that stand at a point above the arms would leave the
   * screen with it. The picture's words (that the numbers are invented, that the model is an illustration) are then
   * held at one place of the screen: the top of the room the cards leave, at the distance of the picture's middle.
   */
  pin(notes, stage) {
    if (!this.id || !stage?.camera) return;
    const { left = 0, right = 0 } = stage.insets || {}, camera = stage.camera;
    const x = left + (stage.width - left - right) / 2, y = PINNED_AT + (stage.width < WRAPS_UNDER ? WRAPPED_LOWER : 0);
    const at = (this.pinnedAt ??= new T.Vector3());
    at.set((x / stage.width) * 2 - 1, 1 - (y / stage.height) * 2, 0.5).unproject(camera).sub(camera.position).normalize().multiplyScalar(stage.rig.distance).add(camera.position);
    for (const note of notes) note.anchor.copy(at);
  }

  /** What a model says of itself, from the first arm's (every arm's is the same model): null where none is drawn. */
  says() {
    const arm = this.view.arms[0];
    return this.id && arm ? this.of(arm).model.says() : null;
  }

  /**
   * What an entity's panel says where a model draws it: { drawn, plain, sections }, or null. `shapes` is what the
   * panel would have said the entity is drawn as.
   */
  wordsOf(arm, entity, shapes) {
    const scene = this.id ? this.of(arm) : null;
    if (!scene?.draws(entity)) return null;
    const says = scene.model.says(), turning = scene.binding.turning.find((part) => part.entity === entity);
    // Where the model placed this part's foot itself (its mount is schematic), the part's panel says so.
    const foot = turning ? (scene.model.footSays?.(scene.binding.turning.indexOf(turning)) ?? null) : null;
    const link = (source) => ({ text: source.text, url: source.doi ? `https://doi.org/${source.doi}` : source.url });
    return {
      drawn: `The viewer's model of ${says.label}: an illustration, not a run. The run's own shapes (${shapes}) are a press away, under “Drawn as” on the card.`,
      plain: `${ILLUSTRATION}. Its form is the viewer's model of ${says.label}; its motion is the run's.`,
      sections: [
        {
          title: `The model drawn · ${ILLUSTRATION}`,
          count: false, // its items are no count of anything
          shown: 16,
          items: [
            { label: "What it is", lines: [says.form] },
            { label: "What the run records of it", lines: [!turning ? says.moved : foot ? `This part's angle${turning.state ? " and its state" : ""}: its thread turns as the part's own frame turns, by the amount recorded and no more. Where the thread stands is not the run's: see below.` : `This part's angle${turning.state ? " and its state" : ""}: its thread stands in the part's own frame, which the recorded angle turns, by the amount recorded and no more.`] },
            ...(foot ? [{ label: "Where its foot stands", lines: [foot] }] : []),
            ...says.sizes.map(([label, text]) => ({ label, lines: [text] })),
            { label: "The picture's own choices", lines: says.choices },
            { label: "Sources of its sizes", lines: ["The species' file, as the Scope view reads it."], links: says.sources.map(link) },
          ],
        },
      ],
    };
  }

  dispose() {
    this.forget();
    if (typeof this.building === "function") this.view.stage?.afterRender.delete(this.building);
    else if (this.building !== null) clearTimeout(this.building);
    this.building = null;
  }
}

/**
 * What the legend says of a model drawn: { items, notes, scale }, or null where the runs' own shapes are drawn. `scale`
 * is the key to a recorded state's tones on the turning parts, for while no quantity is chosen to colour by.
 */
export function bodyLegend(view) {
  const bodies = view.bodies, says = bodies?.says?.();
  if (!says) return null;
  const scene = bodies.of(view.arms[0]), state = scene.stateTrack, steps = scene.stateScale?.legend.steps ?? null;
  const cited = says.sources.map((source) => source.short).filter(Boolean);
  // The legend has little room beside a card. `stays` is what stays in the legend's view under the model's key
  // (spatial_legend.js), with a colour chosen or without: that it is an illustration and whose; where the run's mounts
  // are schematic, that they are and where the model put the feet; and that the run's own shapes are a press away.
  // The other notes: what it is drawn as, what of it is the run's, where the rest comes from, and where the rest is
  // said in full.
  const first = `${ILLUSTRATION}. The body is the viewer's model of ${says.species}, moved as the run recorded.`, last = "The run's own recorded shapes are a press away: “Drawn as” on the card.";
  return {
    items: [{ label: `${ILLUSTRATION}. The viewer's model of ${says.species}`, swatch: "sp-model", passive: true }],
    stays: [first, ...(says.mounts ? [says.mounts] : []), last],
    notes: [
      first,
      says.form,
      `${says.moved} The rod's length and width are the run's too: its declared capsule. The rest is the model's: its other sizes are the species' file's, from ${cited.length} sources (${cited.slice(0, 2).join("; ")}${cited.length > 2 ? "; and others" : ""}), which a part's panel lists with the picture's own choices.`,
      // Where the run's mounts are schematic: that they are, and where the model put the feet (these words stay in view).
      ...(says.mounts ? [says.mounts] : []),
      // The key to a state's tones has no room for words of its own: they stand here, for while it is shown.
      ...(state && steps ? [`Each thread takes the tone of its turning part's recorded state: the key gives each tone its word.`] : []),
      last,
    ],
    scale: state && steps ? { label: `${state.label}, on each thread`, unit: "", steps, said: `Each thread takes the tone of its turning part's recorded state. Origin: ${state.declared.origin.kind}${state.declared.origin.provider_ref ? ` (${state.declared.origin.provider_ref})` : ""}.` } : null,
  };
}
