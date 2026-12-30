// <cells-legend>: what the forms and colours mean. The first block lists the lens's
// main distinction (status, or how sure a protein mapping is); clicking an entry shows
// only those parts. An optional second block is a filter of another kind. A view that
// colours by a magnitude gives a scale instead: the ramp with its limits and unit.

import { h, emit, statusSwatch } from "./dom.js";

/** A list of notes longer than NOTE_LINES shows its first NOTE_FIRST, and the rest behind one disclosure. */
const NOTE_LINES = 5;
const NOTE_FIRST = 4;

class CellsLegend extends HTMLElement {
  /**
   * title    the block's name, shown on the toggle of a narrow screen
   * items    [{ id, label, description, count, swatch, held }] (`held`: a key a wide window's column keeps in view at its foot)
   * isolate  the id shown alone, or null
   * filter   { title, unit, items: [{ id, label, title, count }], active, folded } or null; folded: the block
   *          starts closed under its title, to leave room (it opens on a press, or while it filters)
   * findings { title, unit, items: [{ id, label, title, count, swatch }], active } or null: a further
   *          block that filters, each entry with the mark it is drawn with (what a species' atlas found)
   * note     { swatch, text, more } or null: `text` one paragraph of words, or a list of short notes, each on a line of its own
   *          (more than NOTE_LINES: the first NOTE_FIRST, and the rest behind one disclosure that stays open once opened).
   *          `more`, where a view gives it beside a paragraph, is further words that need not stay in the legend's
   *          view: they stand above the note and scroll with the keys, so that a note that stays in view (`example`)
   *          keeps to its mark and leaves the keys their room
   * scale    { label, unit, gradient, ticks: [{ at, text }], marks: [{ at, text }], steps: [{ colour, text }] } or null
   * keys     [{ key, text }]: other marks drawn in the scene, each with a small picture
   * layers   { title, rows: [{ channel, label, options: [{ id, label, on, off, busy, title }], problem }],
   *            cannot: [{ id, label, why }], strength: { options: [{ id, label, on }] }, keys: [{ key, text, chips }], hint, details,
   *            time: { label, options: [{ id, label, title, on }] }, example } or null:
   *          the switch for quantity layers (schema/QUANTITY_LAYERS.md): one layer on each channel, the signs
   *          the layers add to the scene (a key may list `chips`, [{ colour, label }]: each ion's colour beside its name),
   *          a hint on how to see a layer that waits for a cell to be chosen, and the id of the panel that says
   *          what stands behind them; `time` is the slow-down of a layer that moves (true speed, or slowed), and
   *          `example` the words an example run keeps in the legend ("Invented numbers · no run of Cells' engine"), or an illustration in the
   *          Cell view ("Illustration: not a run"); `compact` the one line under which a view with little room keeps the
   *          signs, the `cannot` entries and the door to the panel (the Cell view's flux), with the channel's name beside its options
   * example  the words of the example a view plays (its mark), or none: a note that carries them stays in the legend's view
   * folded   the keys and the note start closed (a short window)
   * layersFirst  the switch for layers stands first (a phone with a panel open, where the legend has little room)
   * lead     words that open the legend, before its first block (on a phone, the protein atlas's caveat), or none
   */
  render(chrome) {
    // The same words and the same switches as were drawn last: nothing is drawn again. Drawing
    // them again replaces every button, which loses the place a visitor had scrolled to, and a
    // press that has begun on a button that is then replaced never arrives. While a press is
    // held inside the legend, a change waits until it is let go. (Seen on 16 November 2026: a
    // real press on the Flux switch did not take while the view, flying back from a part, was
    // still reporting changes; frames that come fast make it more likely, not less.)
    let said = null;
    try {
      said = JSON.stringify(chrome ?? null);
    } catch {
      said = null; // what cannot be written out is drawn every time, as before
    }
    if (said !== null && said === this.said && this.firstChild) return;
    if (this.pressed) {
      this.waiting = chrome;
      return;
    }
    this.said = said;
    this.waiting = null;
    this.draw(chrome ?? {});
  }
  /**
   * A living cell's words on how much time goes by, which keep up with the zoom: one piece of the page (`words`), at the head of the legend while the
   * window has no room for it under the look's switch (viewer.js, placePace), or null. It stays through a drawing, and coming or going it draws nothing
   * again. Returns whether it came or went.
   */
  setPace(words) {
    const had = Boolean(this.pace);
    if (words) {
      this.pace ??= h("p", { class: "legend-lead legend-pace" });
      this.pace.append(words);
      if (!this.pace.isConnected) this.querySelector(".legend-body")?.prepend(this.pace);
    } else {
      this.pace?.remove();
      this.pace = null;
    }
    return had !== Boolean(words);
  }
  connectedCallback() {
    if (this.letGo) return;
    this.letGo = () => {
      clearTimeout(this.holding);
      if (!this.pressed) return;
      this.pressed = false;
      // What waited is drawn once the press's own click has been dealt with.
      setTimeout(() => {
        if (this.waiting && !this.pressed) this.render(this.waiting);
      }, 0);
    };
    this.addEventListener("pointerdown", (event) => {
      // A select (Colour) opens a list of its own, whose release the page may never see: it is not held for.
      if (event.target?.closest?.("select")) return;
      this.pressed = true;
      // A press let go where the page cannot see it (outside the window) must not hold changes back for good.
      clearTimeout(this.holding);
      this.holding = setTimeout(this.letGo, 2000);
    });
    window.addEventListener("pointerup", this.letGo);
    window.addEventListener("pointercancel", this.letGo);
  }
  disconnectedCallback() {
    if (!this.letGo) return;
    clearTimeout(this.holding);
    window.removeEventListener("pointerup", this.letGo);
    window.removeEventListener("pointercancel", this.letGo);
    this.letGo = null;
    this.pressed = false;
  }
  draw({ title, items = [], isolate, open, filter, findings, note, scale, scales = [], keys, layers, folded = false, layersFirst = false, colour = null, lead = null, example = null }) {
    // Drawn again while its Colour select has the keyboard, the new select takes it back, so that a second key reaches it.
    const hadColour = this.getRootNode()?.activeElement?.id === "cells-own-colour";
    this.replaceChildren();
    // What colour carries, where a view offers a choice (the protein atlas's own proteins: docs/ATLAS_LOOK.md):
    // chosen at the head of the block that names the colours, which then has a title of its own.
    const chooser = colour?.options?.length
      ? h(
          "label",
          { class: "legend-colour" },
          h("span", { class: "seg-label" }, "Colour"),
          (() => {
            // Escape at the select (closing its list) is the select's own: it does not also step the atlas's trail back.
            const select = h("select", { id: "cells-own-colour", class: "run-select", onchange: () => emit(this, "cells-own-colour", select.value), onkeydown: (event) => event.key === "Escape" && event.stopPropagation() }, colour.options.map(([value, label]) => h("option", { value, selected: value === colour.active }, label)));
            return select;
          })()
        )
      : null;
    const rows = items.map((item) =>
      h(
        item.passive ? "div" : "button",
        {
          // A key with no count (a model system's view, src/ui/entry_views.js) is neither empty nor counted.
          // A key held in view (`held`: one that says what of the picture is an illustration) stands pinned with the colour bar at the
          // foot of a wide window's column (styles.js, .cards-left).
          class: "legend-item" + (!item.passive && isolate === item.id ? " is-on" : "") + (item.count || item.count === undefined ? "" : " is-empty") + (item.held ? " is-held" : "") + (item.held === "said" ? " is-said" : ""),
          type: item.passive ? null : "button",
          title: item.description,
          "aria-pressed": item.passive ? null : String(isolate === item.id),
          onclick: item.passive ? null : () => emit(this, "cells-isolate", isolate === item.id ? null : item.id),
        },
        statusSwatch(item.swatch),
        h("span", { class: "legend-label" }, item.label),
        item.count === undefined ? null : h("span", { class: "legend-count" }, String(item.count))
      )
    );
    // The colour bar's block (its title, the line of what the picture is now, the bar, its ends and words) in one element: in
    // a wide window's column it stands pinned at the column's foot while the rest of the legend scrolls (styles.js, .cards-left).
    const body = h("div", { class: "legend-body" }, this.pace ?? null, lead ? h("p", { class: "legend-lead" }, lead) : null, chooser, chooser ? h("p", { class: "legend-title legend-colour-title" }, title) : null, ...(scale ? this.scaleBlock(scale) : []), ...scales.map((more) => h("div", { class: "legend-scale-more-block" }, this.scale(more))), rows);
    if (layers?.rows?.length || layers?.cannot?.length) {
      const block = this.layers(layers);
      if (layersFirst) body.prepend(block);
      else body.append(block);
    }
    const lines = (keys || []).map((item) => h("p", { class: "legend-key" }, h("span", { class: `key key-${item.key}`, "aria-hidden": "true" }), item.text));
    // On a short window the marks fold away, so the card above the legend has room.
    if (lines.length && folded) body.append(h("details", { class: "legend-keys" }, h("summary", {}, "Marks on the sheet"), lines));
    else body.append(...lines);
    if (filter?.items?.length) {
      const heading = [filter.title, filter.unit ? h("span", { class: "legend-unit" }, filter.unit) : null];
      const entries = filter.items.map((item) =>
        h(
          "button",
          {
            class: "legend-item legend-group" + (filter.active === item.id ? " is-on" : ""),
            type: "button",
            title: item.title,
            "aria-pressed": filter.active === item.id ? "true" : "false",
            onclick: () => emit(this, "cells-together", filter.active === item.id ? null : item.id),
          },
          h("span", { class: "legend-radio", "aria-hidden": "true" }),
          h("span", { class: "legend-label" }, item.label),
          item.count === undefined ? null : h("span", { class: "legend-count" }, String(item.count))
        )
      );
      if (filter.folded) {
        // Once opened it stays open, also when the legend is drawn again.
        const fold = h("details", { class: "legend-fold", open: Boolean(filter.active) || this.foldOpen === true, ontoggle: () => (this.foldOpen = fold.open) }, h("summary", { class: "legend-title" }, heading), entries);
        body.append(fold);
      } else {
        body.append(h("p", { class: "legend-title" }, heading), ...entries);
      }
    }
    if (findings?.items?.length) {
      body.append(
        h("p", { class: "legend-title" }, findings.title, findings.unit ? h("span", { class: "legend-unit" }, findings.unit) : null),
        ...findings.items.map((item) =>
          h(
            "button",
            {
              class: "legend-item legend-group" + (findings.active === item.id ? " is-on" : "") + (item.count ? "" : " is-empty"),
              type: "button",
              title: item.title,
              dataset: { finding: item.id },
              "aria-pressed": findings.active === item.id ? "true" : "false",
              onclick: () => emit(this, "cells-finding", findings.active === item.id ? null : item.id),
            },
            // An entry that is drawn with no mark keeps an empty place for one.
            item.swatch ? statusSwatch(item.swatch) : h("span", { "aria-hidden": "true" }),
            h("span", { class: "legend-label" }, item.label),
            h("span", { class: "legend-count" }, String(item.count))
          )
        )
      );
    }
    // A note that carries an example's words (`example`, the view's mark) stays in the legend's view, at its foot, however
    // long the keys above it run (styles.js .legend-note.is-marked): the mark is never below the legend's fold. A list of
    // notes (an array) is drawn as its own lines and is not marked. In a wide window's column it is held at the foot
    // (`is-held`) unless its view says it need not be (`held: false`: the spatial replay's note of words that stand in view
    // elsewhere, spatial_legend.js).
    const marked = Boolean(example && typeof note?.text === "string" && note.text.includes(example));
    // A view's further words beside a paragraph (`note.more`) stand above the note and scroll with the keys: only the
    // note itself stays in view. (Its class is `legend-note-rest`: `legend-note-more` is the disclosure of a list of notes.)
    const rest = typeof note?.text === "string" && note.more ? note.more : null;
    if (rest && !(folded && lines.length)) body.append(h("p", { class: "legend-note legend-note-plain legend-note-rest" }, rest));
    if (note && !(folded && lines.length)) body.append(Array.isArray(note.text) ? this.notes(note) : h("p", { class: `${note.swatch ? "legend-note" : "legend-note legend-note-plain"}${marked ? " is-marked" : ""}${marked && note.held !== false ? " is-held" : ""}` }, note.swatch ? statusSwatch(note.swatch) : null, note.text));
    else if (note) body.querySelector(".legend-keys")?.append(...[].concat(note.text, rest ?? []).map((text) => h("p", { class: "legend-key legend-key-note" }, text)));
    this.append(
      h(
        "button",
        { class: "legend-toggle", type: "button", "aria-expanded": open ? "true" : "false", onclick: () => emit(this, "cells-legend-toggle") },
        // On a phone, where the legend stands folded to its toggle, the scale's line of what the picture is now stands on it.
        h("span", {}, title, scale?.status ? h("span", { class: "legend-toggle-status" }, scale.status) : null),
        h("span", { class: "chevron", "aria-hidden": "true" })
      ),
      body
    );
    this.classList.toggle("is-open", Boolean(open));
    if (hadColour) this.querySelector("#cells-own-colour")?.focus({ preventScroll: true });
  }
}

/**
 * A list of short notes, each on a line of its own: where there are more than NOTE_LINES, the first NOTE_FIRST, and the
 * rest behind one disclosure that says how many they are; once opened it stays open, also when the legend is drawn again.
 */
CellsLegend.prototype.notes = function ({ swatch, text }) {
  const line = (words) => h("p", { class: "legend-note-line" }, words);
  const shown = text.length > NOTE_LINES ? text.slice(0, NOTE_FIRST) : text, rest = text.slice(shown.length);
  const more = rest.length ? h("details", { class: "legend-note-more", open: this.notesOpen === true, ontoggle: () => (this.notesOpen = more.open) }, h("summary", {}, `${rest.length} more notes`), h("div", { class: "legend-note-lines" }, rest.map(line))) : null;
  return h("div", { class: swatch ? "legend-note" : "legend-note legend-note-plain" }, swatch ? statusSwatch(swatch) : null, h("div", { class: "legend-note-lines" }, shown.map(line), more));
};

/**
 * The main scale: its title, the line of what the picture is now, the colours and their ends in one block (`legend-scale-block`,
 * which a wide window's column pins at its foot: styles.js, .cards-left), and its marks and words after it.
 */
CellsLegend.prototype.scaleBlock = function (scale) {
  const nodes = this.scale(scale), held = /^(legend-scale-title|legend-scale-status|ramp|ramp-ticks|ramp-steps)$/;
  const first = nodes.filter((node) => held.test(node.className)), rest = nodes.filter((node) => !held.test(node.className));
  return [h("div", { class: "legend-scale-block" }, first), ...rest];
};

/** The ramp of a magnitude: the colours, the limits in the shown unit, and any marked value. */
CellsLegend.prototype.scale = function (scale) {
  // A scale whose quantity a view can say more of (the spatial replay: how the run models it) has a press for it at the end
  // of its words, so that the legend takes no more room.
  const more = scale.select ? h("button", { class: "link-button legend-scale-more", type: "button", dataset: { select: scale.select }, onclick: () => emit(this, "cells-select", { id: scale.select }) }, scale.selectWords || "More") : null;
  const head = h("p", { class: "legend-scale-title" }, scale.label, scale.unit ? h("span", { class: "legend-unit" }, scale.unit) : null);
  // What the picture under the scale is now, where it is not the time shown's (a field being read or checked), in view.
  const status = scale.status ? h("p", { class: "legend-scale-status", role: "status" }, scale.status) : null;
  if (scale.steps) {
    // A count: one swatch per step, not a continuous ramp.
    return [head, h("div", { class: "ramp-steps" }, scale.steps.map((step) => h("span", { class: "ramp-step" }, h("i", { style: `background:${step.colour}` }), step.text)))];
  }
  const ramp = h("div", { class: "ramp", style: `background:${scale.gradient}` }, (scale.marks || []).map((mark) => h("i", { class: "ramp-mark", style: `left:${(mark.at * 100).toFixed(2)}%`, title: mark.text })));
  const ticks = h("div", { class: "ramp-ticks" }, scale.ticks.map((tick) => h("span", { style: `left:${(tick.at * 100).toFixed(2)}%` }, tick.text)));
  const marks = (scale.marks || []).map((mark) => h("p", { class: "legend-key" }, h("span", { class: "key key-mark", "aria-hidden": "true" }), mark.text));
  // Whose the quantity is, where the view says (a quantity an experiment states beside its run, not a field of the engine).
  return [head, status, ramp, ticks, marks, scale.said ? h("p", { class: "legend-scale-said" }, scale.said, more ? [" ", more] : null) : more ? h("p", { class: "legend-scale-said" }, more) : null].filter(Boolean);
};

/**
 * The switch for quantity layers: for each visual channel, the layers the run can feed
 * and which one holds it; how strongly the marks are drawn; the layers the run cannot
 * feed, each with the reason; and what stands behind the numbers of those that are on.
 */
CellsLegend.prototype.layers = function ({ title, rows = [], cannot = [], compact = null, strength, keys = [], hint = null, details = null, time = null, example = null }) {
  const short = (label) => label.replace(/^Membrane /, "").replace(/^./, (letter) => letter.toUpperCase());
  const segment = (options, press) =>
    h(
      "span",
      // Each option is as wide as its own words, and what room is left is shared: a long name is not cut while "Off" has room to spare.
      { class: "seg layer-seg", style: `grid-template-columns: repeat(${options.length}, minmax(0, auto))` },
      options.map((option) => h("button", { type: "button", "aria-pressed": String(Boolean(option.on)), "aria-busy": option.busy ? "true" : null, title: option.title || null, dataset: { layer: option.id ?? "" }, onclick: () => press(option) }, option.busy ? "Fetching…" : short(option.label)))
    );
  // A run that offers many channels has each channel's name beside its options, on one line, so that the legend stays short.
  const block = h("div", { class: rows.length >= 5 || compact ? "legend-layers is-dense" : "legend-layers" }, h("p", { class: "legend-title" }, title || "Layers"));
  // A run whose numbers are invented says so for as long as it is shown (rule 6). In a view with little room the
  // switch comes first, so that it is in reach where the legend is capped and scrolls; the notice stands under it.
  const notice = example ? h("p", { class: "layer-example", role: "status" }, example) : null;
  if (notice && !compact) block.append(notice);
  for (const row of rows) {
    block.append(
      h(
        "div",
        { class: "layer-row", role: "group", "aria-label": row.label, dataset: { channel: row.channel } },
        h("span", { class: "layer-channel" }, row.label),
        // "Off" lets go of the layer that holds the channel; another option takes the channel for its layer.
        segment(row.options, (option) => (option.id ? !option.on && emit(this, "cells-layer", { id: option.id, on: true }) : option.off && emit(this, "cells-layer", { id: option.off, on: false })))
      )
    );
    if (row.problem) block.append(h("p", { class: "layer-problem", role: "status" }, row.problem));
  }
  if (strength && rows.length) {
    block.append(h("div", { class: "layer-row", role: "group", "aria-label": "How strongly the layers are drawn", dataset: { channel: "strength" } }, h("span", { class: "layer-channel" }, "Drawn"), segment(strength.options, (option) => !option.on && emit(this, "cells-strength", option.id))));
  }
  if (notice && compact) block.append(notice);
  // The time a layer that moves keeps: true speed as it opens, with a slow-down beside it (rule 3).
  if (time?.kind === "slider") block.append(this.speedSlider(time));
  else if (time) block.append(h("div", { class: "layer-row", role: "group", "aria-label": "How fast the beads' time runs", dataset: { channel: "time" } }, h("span", { class: "layer-channel" }, time.label), segment(time.options, (option) => !option.on && emit(this, "cells-slow", option.id))));
  // A layer that is on and waits for a cell to be chosen says how it is seen.
  if (hint) block.append(h("p", { class: "layer-hint", role: "status" }, hint));
  const lacking = cannot.map((item) => h("p", { class: "layer-cannot", dataset: { layer: item.id } }, h("span", { class: "layer-cannot-name" }, short(item.label)), " ", item.why));
  // The signs the layers add to the scene stay with the switch, each with what it stands for.
  // A colour that stands for an ion is shown beside the ion's name; the words keep the page's own colours.
  const chips = (list) => h("span", { class: "key-chips" }, list.map((chip) => h("span", { class: "key-chip" }, h("i", { style: `background:${chip.colour}`, "aria-hidden": "true" }), chip.label)));
  const signs = keys.map((item) => h("p", { class: item.chips ? "legend-key legend-key-chips" : "legend-key" }, item.chips ? null : h("span", { class: `key key-${item.key}`, "aria-hidden": "true" }), item.chips ? h("span", {}, chips(item.chips), item.text) : item.text));
  // A view with little room for its legend (the Cell view, whose card stands above it) keeps the signs, what is not
  // drawn and the door to the panel under one line, named by `compact`; once opened it stays open.
  if (compact) {
    const door = details ? h("p", { class: "layer-more" }, h("button", { class: "link-button layer-details", type: "button", onclick: () => emit(this, "cells-select", { id: details }) }, "What stands behind them")) : null;
    const inside = [...signs, ...lacking, door].filter(Boolean);
    if (inside.length) {
      const fold = h("details", { class: "legend-keys layer-keys", open: this.layerKeysOpen === true, ontoggle: () => (this.layerKeysOpen = fold.open) }, h("summary", {}, compact), inside);
      block.append(fold);
    }
    return block;
  }
  // Many layers a run cannot feed fold away under one line that says how many; inside, each is named with its reason. Once opened they stay open.
  if (lacking.length > 2) {
    const fold = h("details", { class: "legend-keys layer-cannots", open: this.cannotOpen === true, ontoggle: () => (this.cannotOpen = fold.open) }, h("summary", {}, `${lacking.length} layers this run cannot feed`), lacking);
    block.append(fold);
  } else block.append(...lacking);
  // Many signs fold away under one line, so that the card above the legend keeps its room; once opened they stay open.
  if (signs.length > 3) {
    const fold = h("details", { class: "legend-keys layer-keys", open: this.layerKeysOpen === true, ontoggle: () => (this.layerKeysOpen = fold.open) }, h("summary", {}, "What the layers' signs mean"), signs);
    block.append(fold);
  } else block.append(...signs);
  // What stands behind the layers' numbers is said in the panel, where there is room for it.
  if (details) block.append(h("p", { class: "layer-more" }, h("button", { class: "link-button layer-details", type: "button", onclick: () => emit(this, "cells-select", { id: details }) }, "What stands behind them")));
  return block;
};

/**
 * The Speed row as a slider (the Cell view's flux, layers/cellflux.js, speedRow): `time` is { label, value (0 to 1),
 * marks: [{ at, label }], slowAt(position), short(position), words(position) }. True speed at its start; its marks
 * stand under it on one line, each with its words but the end, which has its tick alone. Dragged, it tells the page at once (`cells-slow` with `live`), so that the picture
 * follows the hand; let go, it tells it once more, and the legend is written again. Arrow keys step it, Home and End
 * go to its ends; a screen reader hears the speed in words. At least 44 px tall to the touch.
 */
CellsLegend.prototype.speedSlider = function (time) {
  const now = h("span", { class: "speed-now", style: "font-variant-numeric: tabular-nums; font-weight: 600; min-width: 7.5em; text-align: right; color: var(--fg)" }, time.short(time.value));
  const input = h("input", {
    type: "range",
    class: "speed-slider",
    min: "0",
    max: "1",
    step: "0.005",
    value: String(time.value),
    "aria-label": "Speed of what flows",
    "aria-valuetext": time.words(time.value),
    title: time.words(time.value),
    style: "width: 100%; height: 44px; margin: 0; accent-color: var(--accent); background: transparent; cursor: pointer",
  });
  const tell = (live) => {
    const position = Number(input.value);
    input.setAttribute("aria-valuetext", time.words(position));
    input.title = time.words(position);
    now.textContent = time.short(position);
    emit(this, "cells-slow", { slow: time.slowAt(position), live });
  };
  // Let go after a press or a drag, the legend is written again (its words follow the speed). Moved by the keys, it is
  // written again only when the slider loses the focus, so that the keys keep working on the slider the hand is on.
  let pressed = false, keyed = false;
  input.addEventListener("pointerdown", () => (pressed = true));
  input.addEventListener("input", () => tell(true));
  input.addEventListener("change", () => {
    if (pressed) {
      pressed = false;
      tell(false);
    } else keyed = true;
  });
  input.addEventListener("blur", () => {
    if (!keyed) return;
    keyed = false;
    tell(false);
  });
  // The marks: a tick at each, and under it the words of the start and of the two marks between (a thousandfold at the
  // middle, a millionfold at three quarters: the user, 17 November 2026). They keep to one line: the first stands inside
  // the row's start, a mark past two thirds of the way leans back from its tick so that its words end inside the row,
  // and the end has its tick alone (its speed is said beside the row's name once the slider is there).
  const last = time.marks.length - 1;
  const lean = (mark, k) => (k === 0 ? "0" : k === last ? "-100%" : mark.at > 2 / 3 ? "-12px" : "-50%");
  const tick = (mark, k) => (k === 0 ? "left: 0" : k === last ? "right: 0" : mark.at > 2 / 3 ? "left: 12px" : "left: 50%");
  const marks = h(
    "div",
    { class: "speed-marks", "aria-hidden": "true", style: "position: relative; height: 23px; margin: -10px 8px 0; font-size: 12px; line-height: 1.2; color: var(--muted)" },
    time.marks.map((mark, k) =>
      h(
        "span",
        { style: `position: absolute; top: 8px; left: ${(mark.at * 100).toFixed(2)}%; transform: translateX(${lean(mark, k)}); white-space: nowrap; padding: 0 1px; min-width: 1px; min-height: 1em` },
        h("i", { style: `position: absolute; ${tick(mark, k)}; top: -8px; width: 1px; height: 5px; background: currentColor` }), // clear above the words, so that no tick reads as an apostrophe
        k === last ? "" : mark.label
      )
    )
  );
  // Its name and the speed in force on one line; the slider under them, the whole width of the legend.
  return h(
    "div",
    { class: "layer-row speed-row", role: "group", "aria-label": "How fast the time of what flows runs", dataset: { channel: "time" }, style: "display: block; padding: 2px 8px 0" },
    h("div", { style: "display: flex; justify-content: space-between; align-items: baseline; gap: 8px" }, h("span", { class: "layer-channel" }, time.label), now),
    input,
    marks
  );
};

customElements.define("cells-legend", CellsLegend);
