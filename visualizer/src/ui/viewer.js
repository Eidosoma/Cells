// <cells-viewer>: the whole viewer as one custom element. Give it a scene (a JSON
// script child, the `scene` property or a `src` URL) and it draws it, with a lens
// switch, a legend, a list of parts and a detail panel.
//
//   <cells-viewer lens="cell"><script type="application/json">{...}</script></cells-viewer>
//
// Events: "cells-ready" once drawn; "cells-selected" with { id } when the selection changes.

import { css } from "./styles.js";
import { h, barLength, formatDate, svg } from "./dom.js";
import { focalOf } from "../core/focal.js";
import { CHOICES } from "../core/quality.js";
import "./legend.js";
import "./index.js";
import { item as listed } from "./panel.js";
import "./timeline.js";
import { SceneModel } from "../scene/model.js";
import { Stage } from "../core/stage.js";
import { LabelLayer } from "../core/labels.js";
import { StackLens } from "../lenses/stack.js";
import { CellLens, defaultSpecies, MODELLED } from "../lenses/cell.js";
import { keepsPicture } from "../lenses/cell_living.js";
import { ProteinLens, defaultAtlas, inSpecies } from "../lenses/proteins.js";
import { loadBeside } from "../lenses/protein_shelves.js";
import { ReplayLens } from "../lenses/replay.js";
import { canonicalAddress } from "../lenses/laws_data.js";
import { makeLawsView } from "../lenses/laws_star.js";
import { doorsFor as lawsDoors, textSections as lawsSections, textDescribe as lawsDescribe } from "../lenses/laws_card.js";
import { LAWS_CSS } from "../lenses/laws_styles.js";
import { MachinesLens } from "../lenses/machines.js";
import { doorsFor as machinesDoors, textSections as machinesSections, textDescribe as machinesDescribe, present as machinesPresent, owns as machinesOwn } from "../lenses/machines_card.js";
import { MACHINES_CSS } from "../lenses/machines_styles.js";
import { standingBeside } from "../lenses/map_standing.js";
import { Catalogue } from "../replay/catalogue.js";
import { chartOf, tableOf, armWords, unitSign, wordedTicks } from "../replay/sweep.js";
import { SMALL, widthOf } from "../charts/scene.js";
import { renderAtlasNav } from "./atlas_nav.js";
import { nameProtein, renderProteinKey, PROTEIN_KEY_CSS } from "./protein_key.js";
import { modelSystemOf, modelSystems, switchRows, switchSections } from "../scene/entries.js";
import { askLife, lifeAsked, lifeIn, speciesAt, stageFromAddress, writeStage } from "../scene/life_stages.js";
import { makeEntryLens, entryTab } from "./entry_views.js";
import { SpatialLens } from "../lenses/spatial.js";
import { MANIFEST_FILE, ReplayProblem } from "../spatial/contract.js";
import { filesOfFolder, filesResolver, httpResolver } from "../spatial/resolver.js";
import { FetchWaits } from "../lenses/spatial_fetch.js";
import { keepStorage, packageKeep } from "../lenses/spatial_keep.js";
import { cameraOf } from "../lenses/spatial_link.js";
import { makeTissueLens } from "../lenses/tissue_line.js";
import { isPart, partDoors, openingPart } from "./tissue_part.js";
import { LandingLens, LANDING_CSS } from "./landing.js";
import { experimentPaper } from "./experiment_paper.js";
import { CARD } from "../replay/landing.js";
import "./model_views.js"; // the views of model systems, each registered beside itself
import { busyReasons } from "../core/busy.js";
import { readHost, unlistedIdOf } from "../core/host.js";
import { addressOf, entryOf, readFiles } from "../core/files.js";
import { WaitBar } from "../core/waits.js";
import { AboutPart, ABOUT_CSS } from "./about.js";
import { PHONE_PAGE, WIDE_PAGE, isPhone, isWide } from "../core/border.js";

// The views, in the order of the switch. "label" is a tab's title, "short" its title on a narrow screen: each is
// stated here and nowhere else (the checks and tests read them from this list). A view keeps its own name in prose
// (the Cell view, the Protein atlas, the Laws library); only its tab is titled here. The titles and their order were
// decided on 17 November 2026.
// "needs" says what the scene must hold for the view to be offered (it is given the page too: see the Experiments tab's).
// From this width up the species switch stands in the bar; below it, in the view's card.
const SPECIES_IN_BAR = 1000;
// In a wide window's left column, what is pinned at its foot (liftCards) is together at most this share of the column's
// height, so that the card above is never wholly covered.
const PINNED_MOST = 0.6;
/** On a phone: how far under the bar and its row of buttons the picture's own words count as standing at its head, in pixels (placeSheet). */
const WORDS_AT_HEAD = 90;

/** A view's words of the page's address, taken away on the way back to the landing (writeAddress) and from a copied link before its own are set (linkAddress). */
const VIEW_WORDS = Object.freeze(["run", "part", "example", "package", "body", "path", "field", "exchange", "trails", "population", "compare", "space", "opening", "centre", "runs", "time", "side", "record", "layers", "strength", "play", "picture"]);
/** The camera's words of a play package's address (src/lenses/spatial_link.js, cameraOf). */
const CAMERA_WORDS = Object.freeze(["azimuth", "polar", "distance", "target", "up"]);

// The views whose scene's names are drawn larger (styles.js, `.labels.is-large`): the Engine map, Scope, the Laws library and
// the Machines bench, by the key setLens shows them under. A view that takes one's place (a model system's, an example's part,
// a play package) and every other view keep the sizes they had.
const LARGE_LABELS = new Set(["engine", "cell", "laws", "machines"]);
// The room the names leave the look's switch and its notes, from the foot of their box up: the switch and two notes
// as they stand at 1280 by 800 (130 px).
const LOOK_ROOM = 132;
// The least window, with no panel open, that shows the choice of a quality level as four words side by side; and
// the widths between which the Cell view's names reach up into the right corner under the bar (graphicsPlace).
const GRAPHICS_ROOM = { width: 1600, height: 900, low: 960, bar: 1240 };
// A window with no room for a card at each side (styles.js has the same words): with a panel open its folded cards' line stands under the bar.
const TIGHT = `${WIDE_PAGE} and (max-width: 1023px), ${WIDE_PAGE} and (max-width: 1279px) and (max-height: 540px)`;
// A window no taller than this is a phone held sideways (styles.js: the bar in one row, the Scale's strip under it).
const SHORT = 540;
// A phone's window no taller than this has no room for a view's open card, its notes and its picture (a phone of 640 to 670 pixels, its browser's bars in sight).
const LOW_PHONE = 700;
// A small phone held sideways: it folds its cards as an upright one does, and a panel stands at its side, not over its foot (styles.js has the same words).
const SIDE = `(min-width: 640px) and ${PHONE_PAGE} and (max-height: 540px)`;

// Whether the scene carries runs of the first replay path (src/lenses/replay.js) for the Experiments tab to show: a page
// exported without that view keeps its runs, hidden, for the cell view's flux.
const firstPath = (scene) => Boolean(scene.replays?.runs?.length && !scene.replays.hidden);

const LENSES = [
  { id: "cell", label: "Scope", short: "Scope", styles: PROTEIN_KEY_CSS, make: (stage, model, labels, first) => new CellLens(stage, model, labels, first) },
  // The Machines catalogue (schema/MACHINE_CATALOGUE.md), by species. "present": how it shows a part of another view's that it holds too (a unit with laws).
  { id: "machines", label: "Machines", short: "Machines", needs: (scene) => scene.catalogue?.entries?.length || Object.keys(scene.catalogue?.benches || {}).length, owns: machinesOwn, doorsFor: machinesDoors, textSections: machinesSections, textDescribe: machinesDescribe, present: machinesPresent, styles: MACHINES_CSS, make: (stage, model, labels) => new MachinesLens(stage, model, labels) },
  { id: "proteins", label: "Proteins", short: "Proteins", needs: (scene) => scene.proteins, make: (stage, model, labels) => new ProteinLens(stage, model, labels) },
  { id: "engine", label: "Engine", short: "Engine", make: (stage, model, labels) => new StackLens(stage, model, labels) },
  // The Laws library (schema/LAWS_LIBRARY.md). "owns": the ids it makes itself, so that an address or a link from
  // another view opens it; "doorsFor": the doors it offers on other views' parts; "textSections" and "textDescribe":
  // its list and panel where no 3D can be drawn; "styles": its legend's swatches.
  { id: "laws", label: "Laws", short: "Laws", needs: (scene) => scene.laws?.pieces?.length, owns: (id) => id.startsWith("laws:"), doorsFor: lawsDoors, textSections: lawsSections, textDescribe: lawsDescribe, styles: LAWS_CSS, make: makeLawsView },
  // "hidden": a page exported without the Experiments view keeps its replays, since the cell view's flux reads a species' looping run from them.
  // It opens on its landing, a page of cards (src/ui/landing.js), whose styles it brings. It is offered too where the page
  // has play packages of the spatial replay (packagesBase: its own local server's, or those a site's release carries),
  // which its landing lists, with or without those runs.
  { id: "experiments", label: "Experiments", short: "Runs", needs: (scene, page) => firstPath(scene) || Boolean(page.packagesBase()) || page.pageKind() === "unlisted", styles: LANDING_CSS, make: (stage, model, labels) => new ReplayLens(stage, model, labels) },
];

class CellsViewer extends HTMLElement {
  static get observedAttributes() {
    return ["lens"];
  }

  connectedCallback() {
    if (this.connection) return;
    this.connection = new AbortController();
    const { signal } = this.connection;
    // "species" is the one species the page shows: the levels and the cell of the cell view and the
    // species' side of the protein atlas follow it. It stays while the page is open. "atlas" is
    // the same choice under its earlier name.
    // "stage" is the life stage the Scope view shows the species at, where its file gives stages (schema/SPECIES_STAGES.md).
    this.state = { lens: null, selected: null, isolate: null, legendOpen: false, indexOpen: false, railOpen: false, viewOpen: false, species: null, atlas: null, example: null, part: null, landing: false, stage: null };
    this.lenses = new Map();
    this.navigation = 0;
    // What the page's host allows (src/core/host.js): the site's releases say so in a block of their own; without one, as on the artifact.
    this.host = readHost(this.ownerDocument);
    // Where a release keeps the files the page fetches (src/core/files.js): a block of its own; without one, beside the page.
    this.files = readFiles(this.ownerDocument);
    if (!this.shadowRoot) this.attachShadow({ mode: "open" });
    this.buildChrome();
    this.waitBar = new WaitBar(this.waitLine);
    this.loadScene(signal).then(
      (scene) => { if (!signal.aborted) this.start(scene); },
      (error) => { if (!signal.aborted) this.fail(`The map's data could not be read (${error.message}).`); }
    );
  }

  disconnectedCallback() {
    if (!this.connection) return;
    this.connection.abort();
    this.waitBar?.dispose();
    this.closeSpecies({ focus: false });
    this.about.closeLine({ keep: false });
    this.current?.deactivate();
    this.current = null;
    for (const lens of this.lenses.values()) lens.dispose?.();
    this.lenses.clear();
    this.landingView?.dispose();
    this.stage?.dispose();
    this.stage = this.model = this.labels = this.landingView = null;
    this.panelEvidence = null;
    this.atlasNav = this.proteins = this.speciesList = this.speciesVeil = this.speciesMenu = null;
    this.scaleKey = this.widthSeen = this.centredWidth = this.narrowSeen = undefined;
    this.openedCard = this.sweepPicked = this.pressedLabel = null;
    this.shadowRoot.replaceChildren();
    this.connection = null;
  }

  attributeChangedCallback(name, _old, value) {
    if (name === "lens" && this.model && value && value !== this.state.lens) this.setLens(value);
  }

  // ------------------------------------------------------------ loading

  async loadScene(signal) {
    if (this.scene) return this.scene;
    const inline = this.querySelector('script[type="application/json"]');
    if (inline) return JSON.parse(inline.textContent);
    const src = this.getAttribute("src");
    if (src) {
      // Asked for once; where that one request is lost (a phone's network), again by itself after growing pauses, and past them at a
      // press (src/lenses/spatial_fetch.js, FetchWaits). A file that is not there, and an abort, are handed on at once.
      const waits = (this.sceneWaits = new FetchWaits());
      this.sayScene(waits);
      const response = await waits.fetch(src, { signal });
      if (!response.ok) throw new Error(`${src}: ${response.status}`);
      return JSON.parse(new TextDecoder().decode(await response.arrayBuffer()));
    }
    throw new Error("no scene given");
  }

  /** What the page says while its data has not arrived: that it asks again, then "Try again"; nothing once it is here, and nothing at an ordinary opening. */
  sayScene(waits) {
    const words = h("span", { role: "status" }), again = h("button", { class: "pill-button fallback-again", type: "button", hidden: true, onclick: () => waits.retry() }, "Try again");
    waits.listen(() => {
      const waiting = waits.size > 0;
      again.hidden = !waiting || (again.hidden && !waits.held); // it stays while its press is tried: the keyboard keeps its place
      if (waiting && this.fallback.hidden) {
        this.fallback.replaceChildren(words, again);
        this.about.uncover(); // the site's cover stands over the page until it has drawn, over these words too
      }
      words.textContent = !waiting ? "" : waits.held ? "The map's data did not arrive." : "The map's data did not arrive. Asking for it again…";
      this.fallback.hidden = !waiting;
      this.hint.hidden = waiting;
    });
  }

  buildChrome() {
    const root = this.shadowRoot;
    this.canvas = h("canvas", { tabIndex: 0, role: "img", "aria-label": "3D map of the Cells simulator. The list of parts gives the same content as text." });
    this.labelBox = h("div", { class: "labels" });
    this.switchBox = h("div", { class: "switch", role: "group", "aria-label": "View" });
    this.switchBox.addEventListener("scroll", () => this.fadeTabs(), { passive: true });
    this.speciesBox = h("div", { class: "species", hidden: true });
    this.stamp = h("span", { class: "stamp" });
    this.indexButton = h("button", { class: "pill-button", type: "button", "aria-pressed": "false", onclick: () => this.toggleIndex() }, "List");
    // About (src/ui/about.js): its button after List, the name in the bar's corner as a second way to it, and the line under the bar.
    this.about = new AboutPart(this);
    this.legend = h("cells-legend", { class: "card" });
    this.panel = h("cells-panel", { class: "card", hidden: true });
    this.index = h("cells-index", { class: "card", hidden: true });
    this.caveat = h("p", { class: "caveat", hidden: true });
    this.rail = h("nav", { class: "rail card", id: "cells-rail", hidden: true, "aria-label": "Scale" });
    // On a phone the rail folds behind this button, which names the level shown (styles.js); a wide window does not show it.
    this.railToggle = h("button", { class: "rail-toggle card", type: "button", hidden: true, "aria-expanded": "false", "aria-controls": "cells-rail", onclick: () => this.toggleRail() });
    // The choice of a quality level, folded: where its four words side by side would cover something (a small window, a panel
    // open: graphicsPlace), it is one button in the Scale's own style, beside it, and opens a list with what the page says of the
    // level drawn. Its parts are made once and written in place, so that the keyboard keeps its place when the chrome is drawn again.
    this.graphicsToggle = h("button", { class: "graphics-toggle card", type: "button", "aria-expanded": "false", "aria-controls": "cells-graphics", onclick: () => this.toggleGraphics() }, h("span", { class: "seg-label" }, "Graphics"), h("span", { class: "graphics-now" }, h("span"), h("span", { class: "graphics-more" })), h("span", { class: "chevron", "aria-hidden": "true" }));
    this.graphicsList = h("div", { class: "graphics-list card", id: "cells-graphics", role: "group", "aria-label": "Graphics", hidden: true },
      CHOICES.map(([word, name]) => h("button", { type: "button", dataset: { quality: word }, onclick: () => (this.toggleGraphics(false), this.graphicsToggle.focus({ preventScroll: true }), this.setQuality(word)) }, name)),
      h("p", { class: "graphics-note" }));
    this.graphicsPick = h("div", { class: "graphics-pick", hidden: true }, this.graphicsToggle, this.graphicsList);
    // Left by the keyboard, or by a press elsewhere (listen), the list closes: it lies over the picture.
    this.graphicsPick.addEventListener("focusout", (event) => event.relatedTarget && !this.graphicsPick.contains(event.relatedTarget) && this.toggleGraphics(false));
    this.viewCard = h("div", { class: "view card", id: "cells-view", hidden: true });
    // In every view the Experiments tab opens from its landing (a run, a part, a model system's view), one control in one
    // place, under the bar at the left, leads back to all experiments; the view's card stands under it (styles.js .has-back).
    this.backButton = h("button", { class: "exp-back pill-button", type: "button", hidden: true, "aria-label": "All experiments", onclick: () => this.state.lens === "experiments" ? this.showLanding() : this.current?.back?.() }, h("span", { class: "exp-back-chevron", "aria-hidden": "true" }), h("span", {}, "All experiments"));
    // A sweep's chart, where the experiment shown has one: a card of its own at the right of a wide window (on a phone it stands in the experiment's card).
    this.sweepCard = h("section", { class: "sweep-card card", hidden: true, "aria-label": "Sweep" });
    // On a phone with a panel open the view's card folds behind this button under the bar, so that the picture keeps
    // its room above the panel; a press opens the card over the picture (styles.js). Elsewhere it is not shown.
    this.viewToggle = h("button", { class: "view-toggle card", type: "button", hidden: true, "aria-expanded": "false", "aria-controls": "cells-view", onclick: () => this.toggleViewCard() });
    this.scaleLine = h("span", { class: "scalebar-line" });
    this.scaleText = h("span", { class: "scalebar-text" });
    // The resting look's switch and its few words stand over the scale bar: there they take no room from the labels' column.
    this.lookBox = h("div", { class: "look-box", hidden: true });
    this.scaleBar = h("div", { class: "scalebar", hidden: true }, this.lookBox, this.scaleLine, this.scaleText);
    this.hint = h("p", { class: "hint" }, "Drag to turn · scroll to zoom · click a part");
    this.timeline = h("cells-timeline", { class: "card", hidden: true });
    this.fallback = h("p", { class: "fallback", hidden: true });
    this.waitLine = h("div", { class: "wait", role: "progressbar", "aria-label": "Loading", "aria-valuemin": "0", "aria-valuemax": "100", hidden: true }, h("i"));
    // The view's card and the legend, in one column at the left of a wide window that scrolls as one (fitCard; styles.js
    // .cards-left); on a phone the column is no box of its own and each stands in its own place, as before.
    this.cardsLeft = h("div", { class: "cards-left" }, this.viewCard, this.legend);
    // The card's height changes with what it holds, between fits too (words, a table, the font); the legend's note is found
    // again at each fit, after the legend is drawn. (The legend itself is not watched: the lift changes its height.)
    if (typeof ResizeObserver === "function") {
      this.cardsWatch = new ResizeObserver(() => this.liftCards());
      this.cardsWatch.observe(this.viewCard);
    }
    this.frame = h(
      "div",
      { class: "frame", style: "position:absolute;inset:0" },
      // The first-visit line under the view's names (src/ui/about.js): it yields to them, and every card stands over it.
      h("div", { class: "stage" }, this.canvas, this.about.line, this.labelBox),
      (this.bar = h("header", { class: "bar" }, h("div", { class: "brand" }, this.about.brand), this.switchBox, this.speciesBox, h("div", { class: "bar-end" }, this.stamp, this.indexButton, this.about.button))),
      this.hint,
      this.caveat,
      this.timeline,
      (this.picks = h("div", { class: "picks" }, this.railToggle, this.graphicsPick)), // side by side under the bar on a wide window (styles.js .picks)
      this.rail,
      this.viewToggle,
      this.backButton,
      this.sweepCard,
      this.scaleBar,
      // Where the legend stood: on a phone it is painted over what comes before it, as before; the view's card is now
      // after the way back, as it is read.
      this.cardsLeft,
      this.index,
      this.panel,
      this.fallback,
      this.waitLine
    );
    root.append(h("style", {}, css + ABOUT_CSS + LENSES.map((lens) => lens.styles || "").join("")), this.frame);
    const listen = (name, handler) => root.addEventListener(name, handler, { signal: this.connection.signal });
    listen("cells-select", (event) => this.select(event.detail.id, event.detail));
    // Words typed in the list, where the view finds a part by them (a member of a population by its number): the list is asked again.
    this.index.addEventListener("input", () => this.current?.sectionsByWords && this.renderIndex(), { signal: this.connection.signal });
    listen("cells-isolate", (event) => this.setIsolate(event.detail));
    listen("cells-together", (event) => this.current?.setTogether?.(event.detail));
    listen("cells-finding", (event) => this.current?.setFinding?.(event.detail));
    listen("cells-door", (event) => this.openDoor(event.detail));
    // A species' bench of the Machines catalogue read from beside the page: the list, the panel and the card read it again.
    globalThis.addEventListener?.("cells-bench", () => {
      if (!this.model) return;
      this.renderIndex();
      this.renderPanel();
      this.renderChrome();
    }, { signal: this.connection.signal });
    // The protein atlas: what colour carries on a species' own proteins (its legend's "Colour").
    listen("cells-own-colour", (event) => this.current?.setOwnColour?.(event.detail));
    // Quantity layers of a replay: which layer holds a channel, and how strongly the marks are drawn.
    listen("cells-layer", (event) => this.current?.setLayer?.(event.detail.id, event.detail.on));
    listen("cells-strength", (event) => this.current?.setStrength?.(event.detail));
    listen("cells-slow", (event) => this.current?.setSlow?.(event.detail));
    listen("cells-legend-toggle", () => {
      this.state.legendOpen = !this.state.legendOpen;
      // On a phone the legend's sheet and a view's card never lie over each other: opening the one folds the other.
      if (this.state.legendOpen && isPhone(this.offsetWidth) && this.state.viewOpen) this.toggleViewCard(false);
      this.renderLegend();
      this.placeSheet();
      this.cardsMoved();
    });
  }

  start(scene) {
    const { signal } = this.connection;
    const observe = (target, handler) => {
      const observer = new ResizeObserver(handler);
      observer.observe(target);
      signal.addEventListener("abort", () => observer.disconnect(), { once: true });
    };
    try {
      this.model = new SceneModel(scene);
    } catch (error) {
      this.fail(error.message);
      return;
    }
    const meta = this.model.meta;
    this.mapStamp = [meta.as_of ? `As of ${formatDate(meta.as_of)}` : "", meta.revision ? `main ${meta.revision}` : ""].filter(Boolean).join(" · ");
    // A view is offered only if the scene holds what it draws (the Experiments tab: or the page's server keeps packages).
    this.views = LENSES.filter((lens) => !lens.needs || lens.needs(this.model.raw, this));
    // The runs that can be replayed, read without the 3D stage so the list works without it.
    this.replays = new Catalogue(this.model.raw.replays);
    // The page opens on the species whose file says so; a scene that names no species opens the
    // protein atlas on the inventory's own.
    this.state.species = defaultSpecies(this.model.raw) ?? defaultAtlas(this.model.raw.proteins);
    this.state.atlas = this.state.species;
    if (this.state.species) this.dataset.species = this.dataset.atlas = this.state.species;
    for (const lens of this.views) {
      this.switchBox.append(
        h(
          "button",
          { type: "button", dataset: { lens: lens.id }, "aria-pressed": "false", "aria-label": lens.label, onclick: () => (lens.id === "experiments" && this.state.lens === "experiments" && !this.state.landing ? this.showLanding() : this.setLens(lens.id, true)) },
          h("span", { class: "long" }, lens.label),
          h("span", { class: "short" }, lens.short)
        )
      );
    }
    try {
      this.stage = new Stage({ canvas: this.canvas, host: this, keeps: keepsPicture() });
    } catch (error) {
      this.stage = null;
    }
    if (this.stage) {
      this.labels = new LabelLayer(this.labelBox, this.stage, (id) => this.select(id, { pressed: true }));
      // The panels the labels keep clear of, read at the frame's start, before the view writes its card and the labels
      // their places: read after those writes, each frame's read laid the whole page out again (100 ms a frame at 32
      // bodies of five parts, 9 December 2026). Where none was read this frame (a layout asked outside one), at once.
      this.labels.blocked = () => this.blockedNow ?? this.blockedRects();
      // And the lines over the picture's head and under its foot, and the bar of scale with the look's notes, for words a view finds a place for itself (lenses/body_words.js): the first gives way to a part's name, which may lie over the others; a note keeps clear of them all.
      this.labels.under = () => {
        const origin = this.getBoundingClientRect();
        return [this.about.line, this.caveat, this.scaleBar].filter((element) => !element.hidden && !element.classList.contains("is-waiting")).map((element) => element.getBoundingClientRect()).filter(({ width }) => width).map((box) => ({ left: box.left - origin.left, top: box.top - origin.top, right: box.right - origin.left, bottom: box.bottom - origin.top }));
      };
      // Only where a label stands to be placed: with none, nothing of the page's layout is read at a frame (section 18.23).
      this.stage.onTick(() => ((this.blockedNow = this.labels.wanted() ? this.blockedRects() : null), false));
      this.stage.afterRender.add(() => (this.labels.layout(), (this.blockedNow = null)));
      this.stage.afterRender.add(() => this.updateScaleBar());
      this.stage.onTick((dt, time, real) => this.current?.update(dt, time, real) || false);
      this.stage.onPalette((palette) => {
        for (const lens of this.lenses.values()) lens.applyPalette(palette);
        this.landingView?.applyPalette(palette); // its stills, for the theme
      });
      this.listen();
      // The species switch moves between the bar and the card as the window crosses a width.
      observe(this, () => {
        if (this.clientWidth !== this.widthSeen) {
          this.widthSeen = this.clientWidth;
          // A fold of a narrow window (the rail's, the card's) ends when the window is no longer narrow.
          if (isWide(this.offsetWidth) && (this.state.railOpen || this.state.viewOpen)) {
            this.toggleRail(false);
            this.toggleViewCard(false);
          }
          this.renderChrome(); // the switch may fit the bar again, or no longer
          // The picture's room at the sides is a wide window's (renderPanel sets it): crossing into or out of a narrow
          // window, it is set again, so a narrow window keeps no room the wide one left for the cards.
          const narrow = isPhone(this.offsetWidth);
          const side = this.sidePanel();
          if (this.narrowSeen !== undefined && (this.narrowSeen !== narrow || this.sideSeen !== side)) this.renderPanel();
          this.narrowSeen = narrow;
          this.sideSeen = side;
          // The scene's names may take their size from the window's width (styles.js, `.labels.is-large`): measured again,
          // and placed again at the next frame, so that none is placed by the width it had.
          this.labels.measure();
          this.stage.invalidate();
        } else {
          this.fitCard();
          if (this.lowPhone() !== this.lowSeen) this.renderChrome(); // a low phone's card folds
          if (this.sidePanel() !== this.sideSeen) (this.sideSeen = this.sidePanel()), this.renderPanel(); // its panel goes to the side, or back to the foot
          if (this.graphicsPlace() !== this.graphicsAt) this.renderLook(); // a window made lower or higher
          else this.placePace();
        }
      });
      // On a phone the panel is a sheet along the bottom: what stands on its top edge follows its height.
      observe(this.panel, () => this.placeSheet());
      // And over a timeline at the foot, whatever its height: its words may take a second line.
      observe(this.timeline, () => this.placeStrip());
      // The part of the page a phone's keyboard leaves in sight (it covers the page, and the page is not told in any other way).
      for (const said of ["resize", "scroll"]) globalThis.visualViewport?.addEventListener(said, () => this.placeKeys(), { signal });
      // And the rail's button stands under the bar, however many rows the bar takes (a longer first tab may wrap it).
      document.fonts?.ready.then(() => {
        if (signal.aborted) return;
        this.labels.measure();
        this.renderChrome(); // words are as wide as they will be only now: the species switch may fit the bar, or no longer
        this.stage.invalidate();
      });
    } else {
      this.fallback.hidden = false;
      this.fallback.textContent = "3D drawing is not available in this browser. The list below gives the same content as text.";
      this.hint.hidden = true;
      this.state.indexOpen = true;
      // The Experiments tab's landing stands under the bar with no 3D stage too.
    }
    observe(this.bar, () => this.style.setProperty("--bar-height", `${this.bar.offsetHeight}px`));
    // A press held on the species switch holds the chrome's drawing (renderChrome): the press is taken at its pointer's
    // pressing, let go at its release or cancel, after which what waited is drawn once the click has been dealt with. A
    // release the page never sees (outside the window) lets it go after two seconds.
    const letGo = () => {
      clearTimeout(this.chromeHeldTimer);
      if (!this.chromeHeld) return;
      this.chromeHeld = false;
      if (!this.chromeWaiting) return;
      this.chromeWaiting = false;
      setTimeout(() => this.isConnected && this.renderChrome(), 0);
    };
    this.shadowRoot.addEventListener(
      "pointerdown",
      (event) => {
        if (!event.composedPath().some((element) => element.classList?.contains("species-pick") || element.classList?.contains("species-option"))) return;
        this.chromeHeld = true;
        clearTimeout(this.chromeHeldTimer);
        this.chromeHeldTimer = setTimeout(letGo, 2000);
      },
      { capture: true, signal }
    );
    window.addEventListener("pointerup", letGo, { signal });
    window.addEventListener("pointercancel", letGo, { signal });
    signal.addEventListener("abort", () => {
      clearTimeout(this.chromeHeldTimer);
      this.chromeHeld = this.chromeWaiting = false;
    }, { once: true });
    const query = new URLSearchParams(location.search);
    // "still" turns transitions off, so a screenshot shows the settled state.
    if (query.get("still")) {
      this.frame.classList.add("is-still");
      if (this.stage) this.stage.rig.instant = true;
    }
    // An entry of the switch (schema/ENTRIES.md): `entry=`, or `species=` and `atlas=` as before; `cell=` a cell type of the species shown.
    const entered = query.get("entry") || query.get("species") || query.get("atlas") || (query.get("cell") ? this.state.species : null);
    if (entered) this.setEntry(query.get("cell") && !entered.includes(".") && this.speciesChoices().includes(entered) ? `${entered}.${query.get("cell")}` : entered);
    // The entry the page opened on: what an address of this page that names none showed (the switch writes one when chosen).
    this.openingEntry = this.entryShown();
    // A life stage of the species (`stage=`, schema/SPECIES_STAGES.md), shown when the Scope view is.
    this.state.stage = query.get("stage") || null;
    // The resting look (core/look.js): "look=plain" is the look as it was, "look=full" holds every
    // effect on; "fps=1" shows the frame rate with a switch for each effect, for judging on a device.
    if (this.stage && query.get("look")) this.stage.look.choose(query.get("look"));
    if (this.stage && query.get("fps")) this.stage.look.trial = true;
    // The quality levels (core/quality.js): "quality=" (auto, standard, high, film) wins over the choice this browser kept;
    // "ground=" names the ground behind the views drawn above Standard; "liquid=" (on, off) puts the liquid's look
    // (core/liquid.js) on a view that has it, or takes it off.
    if (this.stage) {
      try {
        globalThis.CSS?.registerProperty?.({ name: "--ground-depth", syntax: "<percentage>", inherits: false, initialValue: "100%" });
      } catch {
        // Told already, by another viewer on the page.
      }
      this.stage.onGround = (name, depth = 1) => {
        if (name && name !== "plain") this.frame.dataset.ground = name;
        else delete this.frame.dataset.ground;
        this.canvas.parentElement.style.setProperty("--ground-depth", `${100 * depth}%`); // how much of the deep ground there is (styles.js): of the picture's own box alone, or every word and card on the page is styled anew with each step of it
      };
      this.stage.groundAsked = query.get("ground");
      this.stage.liquidAsked = query.get("liquid");
      this.stage.quality.onChange(() => this.current && this.renderChrome()); // the switch, and what is said beside it
      this.stage.quality.open(query.get("quality"));
    }
    // "frames=1": a small readout at the foot of the picture of the frames the device really draws (core/stage.js).
    if (this.stage && query.get("frames")) this.stage.showFrames(this.frame);
    // An unlisted experiment's page opens on its experiment unless the address names another tab.
    const wanted = this.addressLens() || this.getAttribute("lens") || (this.pageKind() === "unlisted" && this.views.some((lens) => lens.id === "experiments") ? "experiments" : this.views[0].id);
    // A model system's view in the Experiments tab's place, from its list (`example=gard`; showExample).
    if (this.replays.doors.some((door) => door.entry === query.get("example"))) this.state.example = query.get("example");
    else if (isPart(this.model.raw.replays, query.get("part"))) this.state.part = query.get("part"); // a part of an example (showPart)
    // An unlisted experiment's page plays the one package at its own address, and takes none from a word of the address;
    // where its address names none (or not in the one form), nothing is opened and the landing's place says so.
    else if (this.pageKind() === "unlisted") {
      if (this.unlistedPackage()) this.state.package = this.unlistedPackage();
      else this.state.landing = true;
    }
    // A play package of the spatial replay that this page has (`package=<folder>`; showPackage): its own server's, or one
    // the site's release carries (on the site, one it does not carry is refused in words as it is read: pagePackage).
    else if (this.pagePackage(query.get("package"))) this.state.package = this.pagePackage(query.get("package"));
    // The Experiments tab opens on its landing, a page of cards (decided on 18 November 2026), unless the address names
    // something of a view of its own: a run, a record, layers or their strength (the runs' view); a time, play, or a cell of
    // the tumour tissue (its part, as before); or, in this tab, anything else to choose than a card's detail (`card:`).
    // A page that carries no runs of the first path has no such view: there the tab opens on its landing all the same.
    else {
      const own = ["run", "record", "layers", "strength"].some((key) => query.get(key)), select = query.get("select") || "";
      const named = wanted === "experiments" && ((select && !select.startsWith(CARD)) || query.get("time") || query.get("play"));
      if ((!own && !named) || !firstPath(this.model.raw)) this.state.landing = true;
      else if (!own && !(wanted === "experiments" && select && !select.startsWith("tissue:"))) this.state.part = openingPart(this.model.raw.replays);
    }
    this.setLens(this.views.some((lens) => lens.id === wanted) ? wanted : this.views[0].id, false, null, { size: query.get("size") });
    if (wanted === "laws") this.current?.restore?.(query);
    // A stage named and not drawn cannot be entered: its card opens, over the species at the stage it opens on.
    const named = query.get("stage") && this.lenses.get("cell") ? stageFromAddress(query.get("stage"), this.lenses.get("cell").file).open : null;
    if (named && this.state.lens === "cell") this.select(`stage:${this.lenses.get("cell").file.id}.${named}`);
    if (query.get("size")) this.current?.setSizeMode?.(query.get("size"));
    // The protein atlas: the units of Cells' law inventory ("units") or the species' own proteins ("own").
    if (query.get("show") && !(wanted === "laws" && this.current?.restore)) this.current?.setMode?.(query.get("show"), { user: true });
    if (query.get("colour")) this.current?.setColourBy?.(query.get("colour"));
    if (query.get("scale")) this.current?.goToScale?.(query.get("scale"), true);
    if (query.get("isolate")) this.setIsolate(query.get("isolate"));
    if (query.get("together")) this.current?.setTogether?.(query.get("together"));
    if (query.get("finding")) this.current?.setFinding?.(query.get("finding"));
    // A replay: which run, where the playhead stands, which record colours the sheet.
    if (query.get("time")) this.current?.seek?.(Number(query.get("time")), query.get("side") === "before" ? "before" : "at");
    this.packageWords(query);
    const navigation = this.navigation;
    const stillOpening = () => !signal.aborted && this.navigation === navigation;
    const settle = () => {
      if (!stillOpening()) return;
      if (query.get("record")) this.current?.setRecord?.(query.get("record"));
      // Quantity layers: "layers=junction-drops,-voltage-relief" switches the first on and the second off; "strength=bold".
      if (query.get("strength")) this.current?.setStrength?.(query.get("strength"));
      if (query.get("layers")) this.current?.setLayers?.(query.get("layers"));
      const choose = () => {
        const selection = query.get("select");
        const conflictingLens = query.get("lens") && query.get("lens") !== wanted;
        if (selection && (!conflictingLens || this.shows(selection))) {
          this.select(query.get("select"), { fly: true });
          // A part the address names is chosen as the page opens; what a view shows only at a visitor's own choice (flux in the Cell view) waits for one.
          this.current?.openedWith?.(this.state.selected);
        }
        // A stated camera angle or distance has the last word, also over the flight to a selected part; a word that is no
        // number is not read (src/lenses/spatial_link.js, cameraOf). A play package's target and up are its view's (fit).
        const { target: _target, up: _up, ...view } = cameraOf((key) => query.get(key)) ?? {};
        if (this.stage && Object.keys(view).length) this.stage.rig.setView(view);
      };
      // A machine's closer view (schema/MACHINES.md): "machine=<id>", with "detail=1|2|3". It stands until the visitor chooses.
      const machine = query.get("machine") && this.current?.lookCloser ? this.current.lookCloser(query.get("machine"), { address: true, detail: query.get("detail") }) : null;
      if (machine?.then) {
        machine.then((shown) => {
          if (!stillOpening()) return;
          if (shown && !query.get("select")) {
            this.select(`machine:${query.get("machine")}`);
            this.current?.openedWith?.(this.state.selected);
          }
          choose();
        });
      } else choose();
    };
    // A view that loads its data first (a run) is ready a moment later; the others are ready now. The run the address names
    // (`run=`, or a run of the view chosen by `select=run:`) is the one shown and fetched, and not the view's opening run first.
    const chosen = query.get("select")?.startsWith("run:") && this.current?.has?.(query.get("select")) ? query.get("select").slice("run:".length) : null;
    const loading = query.get("run") || chosen ? this.current?.show?.(query.get("run") || chosen) : this.current?.ready;
    if (loading?.then) loading.then(settle).then(() => stillOpening() && query.get("play") && this.current?.player?.play());
    else settle();
    if (query.get("index")) this.toggleIndex(true);
    window.addEventListener("hashchange", () => {
      const name = this.addressLens();
      if (name && name !== this.state.lens) this.setLens(name);
    }, { signal });
    // The browser's back and forward between two entries of this page's own history (keepAddress): what the address names.
    window.addEventListener("popstate", () => this.followAddress(), { signal });
    this.about.start();
    this.dispatchEvent(new CustomEvent("cells-ready", { bubbles: true, composed: true }));
  }

  fail(message) {
    this.fallback.hidden = false;
    this.fallback.textContent = message;
    this.about.uncover();
    this.hint.hidden = true;
  }

  /** What the page is busy with, in words (src/core/busy.js): none at rest. Read-only, for the check tools' waits. */
  busy() {
    return busyReasons(this);
  }

  // ------------------------------------------------------------ lenses

  /** The scene's names drawn larger in the views of LARGE_LABELS, at their own sizes elsewhere; the labels already made are measured again where that changes. */
  sizeLabels(key) {
    const large = LARGE_LABELS.has(key);
    if (this.labelBox.classList.contains("is-large") === large) return;
    this.labelBox.classList.toggle("is-large", large);
    this.labels?.measure();
  }

  /** `first`: what the page's address names of a view as it is made (the Scope view's `size`), so that it is drawn so at once and not twice. */
  setLens(id, fromUser = false, selection = null, first = {}) {
    const spec = this.views?.find((lens) => lens.id === id);
    if (!spec || !this.model) return;
    this.navigation++;
    const changed = this.state.lens !== id;
    this.current?.deactivate();
    if (this.state.lens !== id && this.state.viewOpen) this.toggleViewCard(false); // a phone's folded card starts folded in the next view
    this.state.lens = id;
    this.state.isolate = null;
    if (id === "experiments" && this.state.landing) {
      // The landing needs no 3D stage: it is made where none can be drawn too.
      this.current = this.landingLens();
      this.current.activate();
      this.current.setSelection(this.current.has(this.state.selected) ? this.state.selected : null);
    } else if (this.stage) {
      // A model system shown in the switch takes the Cell view's place (src/ui/entry_views.js): its card at once, its own view once its runs are read.
      // So does one the Experiments tab's list opens (showExample): the same view, in that tab's place.
      const entry = id === "cell" ? modelSystemOf(this.model.raw, this.state.model) : id === "experiments" && this.state.example ? modelSystemOf(this.model.raw, this.state.example) : null;
      // A part of an example (the gap-junction example's tissue line: showPart) takes the tab's place too, with a view of its own.
      const part = !entry && id === "experiments" && this.state.part ? this.state.part : null;
      // A play package of the spatial replay (src/lenses/spatial.js: showPackage) takes the tab's place in the same way.
      const pack = !entry && !part && id === "experiments" && this.state.package ? this.state.package : null;
      const key = entry ? `model:${entry.id}` : part ? `part:${part}` : pack ? `package:${pack.id}` : id;
      // Before the view makes its labels, which are measured as they are made.
      this.sizeLabels(key);
      if (!this.lenses.has(key)) {
        const made = entry ? makeEntryLens(this.stage, this.model, this.labels, entry, { root: this.shadowRoot, autoplay: !this.frame.classList.contains("is-still"), signal: this.connection.signal }) : null;
        made?.ready?.then((view) => {
          if (!view) return;
          if (this.lenses.get(key) === made.lens) this.swapLens(key, view);
          else view.dispose?.();
        });
        // From a part, its networks: the whole's opening run, not whatever run the runs' view held last (another card's).
        const whole = part ? (this.model.raw.replays?.experiments || []).find((item) => item.id === part)?.part_of : null;
        const lens = made ? made.lens : pack ? new SpatialLens(this.stage, this.labels, { resolver: pack.resolver, name: pack.name, local: this.localPage(), unlisted: pack.unlisted === true, root: this.shadowRoot, autoplay: !this.frame.classList.contains("is-still"), species: this.model.raw.species || [], hints: true, fetches: pack.fetches ?? null }) : part ? makeTissueLens(this.stage, this.model, this.labels, part, { root: this.shadowRoot, back: () => this.showExample(null, { run: whole ? this.replays.openingRun(whole) : null }), open: (id) => this.showPart(id) }) : spec.make(this.stage, this.model, this.labels, first);
        lens.onChrome = () => {
          if (this.current === lens) this.renderChrome();
        };
        // What a read that ended asks of the page (a field's row, an exchange's stretch, every body's trail, a check's verdict):
        // the chrome built once, after the next frame is drawn, however many such reads end before it, so that a picture
        // waits for no chrome and no read's words are built twice (VIEWER_AND_PACKAGER.md, section 18.23). A chrome built in
        // between takes its place. The field's words of what is drawn are the legend's alone: the legend is drawn again.
        lens.onChromeSoon = () => this.current === lens && this.chromeSoon();
        lens.onLegend = () => {
          if (this.current === lens) this.renderLegend();
        };
        // The page's own scene, in which a play package's cards find the viewer's Laws library and Engine map, to resolve the
        // pieces a run names and to address their cards and places (src/lenses/spatial_modelled.js, libraryOf).
        if (pack) lens.pageScene = this.model.raw;
        if (lens.address && id === "laws") lens.onAddress = () => {
          if (this.current === lens) this.writeAddress({ laws: lens.address(), select: lens.selected });
        };
        // A play package's view writes what a link needs to open the same picture again, each under its own key: the body
        // model its runs are drawn with (`body=`, src/lenses/spatial_body.js) and its charts (`charts=`,
        // src/lenses/spatial_workbench.js), with the package they are of. Only of a package this page's server keeps: a
        // folder the visitor chose has no address.
        if (pack && pack.resolver?.kind === "http" && lens.address) lens.onAddress = () => {
          const own = lens.address();
          // An unlisted experiment's page names its package by its own path, never by a word of the address.
          if (this.current === lens) this.writeAddress({ own: { ...own, package: !pack.unlisted && (own.charts || own.body || own.path || own.colour || own.field || own.exchange || own.trails || own.compare || own.space || own.population || own.opening || own.select || own.centre || own.runs) ? pack.id : undefined } });
        };
        // And the link to the view as it stands (the card's "Copy a link to this view": spatial_link.js), made whole here and
        // never written into the page's own address.
        if (pack && pack.resolver?.kind === "http" && lens.link) lens.onLink = () => (this.current === lens ? this.linkAddress({ ...lens.link(), package: pack.unlisted ? undefined : pack.id }) : null);
        // A package's hint that opens a part's card (spatial_hints.js, `select`): the part is chosen as the page chooses any,
        // without a flight (the hint's camera and the part it keeps in the middle stand).
        if (pack) lens.onSelect = (chosen) => this.current === lens && this.select(chosen);
        // A view whose list of parts says something of the playhead's time (a population's members alive then) asks for the list again.
        lens.onIndex = () => {
          if (this.current === lens) this.renderIndex();
        };
        // A view whose parts change under an open panel (another run is loaded) asks for it again.
        lens.onPanel = () => {
          if (this.current === lens) this.renderPanel();
        };
        // A view that changes what it draws (the protein atlas: the machines, or the species' own
        // proteins): what was chosen and filtered belonged to the other drawing.
        lens.onMode = () => {
          if (this.current !== lens) return;
          this.state.isolate = null;
          if (this.state.selected && !this.shows(this.state.selected)) this.state.selected = null;
          this.renderChrome();
          this.renderPanel();
        };
        // A view that opened or closed something of its own (a family of proteins): the card, the list and the panel follow.
        lens.onOpen = () => {
          if (this.current !== lens) return;
          this.renderChrome();
          this.renderPanel();
        };
        // A view that showed something the visitor asked for by a control of its own (a machine's closer view, from the scale rail): its panel opens.
        lens.onShown = (shown) => {
          if (this.current === lens && shown) this.select(shown);
        };
        // The Scope view showed the species at another of its life stages, as the visitor chose on its strip.
        lens.onStage = (stage) => {
          if (this.current === lens) this.stageChosen(stage);
        };
        // The species' whole life, drawn as one changing form, is asked for on its strip, or left there.
        lens.onLife = (on) => {
          if (this.current === lens) this.showLife(on);
        };
        this.lenses.set(key, lens);
      }
      this.current = this.lenses.get(key);
      this.current.setSpecies?.(this.lensSpecies(id));
      if (this.state.stage) this.current.setStage?.(this.state.stage);
      this.current.setCellType?.(this.state.cellType);
      this.current.setAtlas?.(id === "proteins" ? this.proteinAtlasId() : this.state.species);
      this.current.activate();
      this.current.setIsolate(null);
      this.current.setSelection(this.current.has(this.state.selected) ? this.state.selected : null);
    } else this.current = null;
    if (!this.shows(this.state.selected)) this.state.selected = null;
    for (const button of this.switchBox.children) button.setAttribute("aria-pressed", String(button.dataset.lens === id));
    this.showPressedTab();
    if (fromUser) this.writeAddress({ lens: id, select: changed ? selection : undefined, laws: id === "laws" ? this.current?.address?.() : undefined });
    this.renderChrome();
    this.renderPanel();
    this.stage?.invalidate();
  }

  /** The parts the current lens shows, with or without a stage. */
  shownEntities() {
    if (this.current) return this.current.entities();
    if (this.state.lens === "experiments") return this.replays.entities();
    // A view that makes its own parts gives them as text where no 3D can be drawn (the Laws library).
    const text = this.views.find((view) => view.id === this.state.lens)?.textSections;
    if (text) return text(this.model.raw, this.lensSpecies()).flatMap((section) => section.entities);
    return this.model.inLens(this.state.lens);
  }

  shows(id) {
    if (!id) return false;
    if (this.current) return this.current.has(id);
    return this.shownEntities().some((entity) => entity.id === id);
  }

  /** A part by its id: one of the scene's, or one the current view makes itself (a run, a cell of a run). */
  lookup(id) {
    if (!id) return null;
    let entity = this.model.get(id) || this.current?.describe?.(id) || (this.state.lens === "experiments" ? this.replays.describe(id) : null) || (!this.current ? this.views.find((view) => view.owns?.(id))?.textDescribe?.(this.model.raw, id, this.lensSpecies()) : null) || null;
    // A part of another view's that the view shown holds too (a unit with laws, in the Machines catalogue): as that view shows it.
    const present = this.views.find((view) => view.id === this.state.lens)?.present;
    if (entity && present) entity = present(entity, this.model.raw, this.lensSpecies());
    // A door another view offers on this part (the Laws library on an Engine view box that holds its pieces), after the view's own doors.
    const offered = entity ? this.views.filter((view) => view.id !== this.state.lens && view.doorsFor).flatMap((view) => view.doorsFor(entity, this.model.raw, { species: this.lensSpecies(view.id) })) : [];
    // A part is shown as the chosen species has it: a unit with that species' side of the atlas,
    // a level under the species' name for it.
    const linkedEntry = entity && modelSystems(this.model.raw).find(item => item.view?.engine_part === entity.id);
    if (linkedEntry && this.state.lens === "engine") entity = {...entity, doors:[...(entity.doors || []),
      {label:"Open the 3D organism view",lens:"cell",entry:linkedEntry.id},
      {label:"Open the organism's Protein catalogue",lens:"proteins",entry:linkedEntry.id,show:"own"},
      ...(linkedEntry.view.machine_bench ? [{label:"Open the organism's Machines catalogue",lens:"machines",entry:linkedEntry.id}] : []),
    ]};
    const shown = this.state.lens === "proteins" ? (this.current?.asShown ? this.current.asShown(entity) : inSpecies(entity, this.model.raw.proteins, this.state.species)) : this.state.lens === "cell" && this.current?.inSpecies ? this.current.inSpecies(entity) : entity;
    // The engine's own standing beside a part that is exactly one of its pieces (the overlay's `engine_id`), apart from the
    // map's reading, first among its lists; its door to the piece's card only where no other door already opens that card.
    const beside = standingBeside(shown, this.model.raw);
    if (beside) {
      const doors = [...(shown.doors || []), ...offered];
      const more = beside.doors.filter((door) => !doors.some((other) => other.lens === door.lens && other.value === door.value));
      return { ...shown, doors: [...doors, ...more], sections: [beside.section, ...(shown.sections || [])] };
    }
    return shown && offered.length ? { ...shown, doors: [...(shown.doors || []), ...offered] } : shown;
  }

  sections() {
    // A view that finds a part by the words typed in the list (a member of a population by its number: src/lenses/spatial.js) is given them.
    if (this.current) return this.current.sectionsByWords ? this.current.sections(this.index?.search?.value ?? "") : this.current.sections();
    if (this.state.lens === "experiments") return this.replays.sections();
    const text = this.views.find((view) => view.id === this.state.lens)?.textSections;
    if (text) return text(this.model.raw, this.lensSpecies());
    const groups = new Map();
    for (const part of this.shownEntities()) {
      const entity = this.state.lens === "proteins" ? inSpecies(part, this.model.raw.proteins, this.state.species) : part;
      const key = entity.eyebrow || (entity.group === "biology" ? entity.scale || entity.kind : entity.group);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(entity);
    }
    return [...groups].map(([key, entities]) => ({ label: this.model.groups.find((group) => group.id === key)?.label || key, entities }));
  }

  /**
   * A door from a part of one view into another view: open that view and show there what the
   * door names. The foot of a flagellum opens the Protein atlas on the species' own proteins
   * ("show": which of the atlas's two drawings) with one set of them picked out (a mark and its value);
   * a structure of the cell opens it on the shelf of its membrane ("shelf"), with no set picked out.
   */
  openDoor({ lens, show, mark, value, shelf, ids, look, machine, select, find, card, entry, life }) {
    // Out of a species' whole life, from the card of one of its moments, to its stages.
    if (life === false) return void this.showLife(false);
    // A replay's card on the Experiments landing, from its detail: the view the card opens (openCard).
    if (card && this.landingView?.byId?.has(card)) {
      const opened = this.landingView.opened(card);
      if (opened) this.openCard(opened, this.landingView.byId.get(card));
      return;
    }
    // A closer view of a machine (Look closer), in the view shown or, from the Machines catalogue, in the Cell view; or back out of it.
    if (look === "closer") {
      if (lens && lens !== this.state.lens && this.views.some((view) => view.id === lens)) {
        this.select(null);
        this.setLens(lens, true);
      }
      const view = this.current;
      Promise.resolve(view?.lookCloser?.(machine)).then((shown) => shown && this.current === view && this.select(`machine:${machine}`));
      return;
    }
    if (look === "back") {
      this.select(null);
      this.current?.back?.();
      return;
    }
    if (!this.views.some((view) => view.id === lens)) return;
    if (entry) this.setEntry(entry, { user:true });
    this.select(null);
    this.setLens(lens, true);
    const view = this.current;
    Promise.resolve(show && view?.setMode ? view.setMode(show, { user: true }) : view?.ready).then(() => {
      if (this.current !== view) return; // another view was chosen meanwhile
      if (mark) view.setMark?.(mark);
      if (value !== undefined) view.setFinding?.(String(value));
      // Of the set picked out, only the proteins the door names (a machine's part: schema/MACHINES.md).
      if (ids?.length) view.pickIds?.(ids);
      if (shelf !== undefined) {
        view.setMark?.(null); // a set picked out before would stand in the way of the shelf
        view.setFinding?.(shelf);
      }
      // A part the door names in the view it opens (the Machines catalogue's door to a unit in the atlas, or to a part of the cell).
      if (select) this.select(select, { fly: true });
      // A protein the door names (a machine's chain, by its accession): the view's own search finds it, and it opens on it.
      if (find && view?.searchOwn && view?.reveal)
        Promise.resolve(view.searchOwn(find)).then((found) => {
          const hit = (found?.proteins || []).find((item) => String(item.id) === String(find));
          if (hit && this.current === view) view.reveal(hit);
        });
      this.renderChrome();
    });
  }

  // ------------------------------------------------------------ state changes

  select(id, { fly = false, pressed = false, waited = false, visit = false, entry = null } = {}) {
    // A visit from a card to another view (a piece's card in the Laws library, its place on the Engine map): the address
    // it leaves is kept as an entry of the browser's history before anything is written, so that its back returns to it.
    if (visit && id) this.keepAddress();
    // A visit that shows an entry of the switch (a machine on its species' bench, from a turning part's card): the entry
    // is shown first, and written into the visit's own address, as the switch writes it.
    if (visit && id && entry && entry !== this.entryShown()) this.setEntry(entry, { user: true });
    id = canonicalAddress(id, this.model.raw.laws?.viewer_ids?.aliases);
    if (id?.startsWith("laws:")) id = this.lenses.get("laws")?.canonical?.(id) || id;
    if (this.state.about) this.about.toggle(false, { from: false }); // a choice closes About, as it closes any panel
    // An id a view makes itself (laws:…), named by an address or a link from another view: that view opens first.
    // The view shown keeps an id it holds itself (a machine's closer view in the Cell view keeps `machine:<id>`).
    const owner = id && !this.current?.has?.(id) && this.views?.find((view) => view.owns?.(id));
    if (owner && owner.id !== this.state.lens) this.setLens(owner.id, true, id);
    // A view still reading what would name it (a species' bench of machines, for a part of one): the choice waits for it, once.
    const view = this.current, waiting = id && !waited ? view?.waitsFor?.(id) : null;
    if (waiting) {
      waiting.then(() => this.current === view && this.select(id, { fly, pressed, waited: true }));
      return;
    }
    if (id && !this.lookup(id)) return;
    if (id && !this.shows(id)) {
      if (!this.model.get(id)) return; // a part of a view that is not the one shown
      // The part lives in another view: go there.
      const home = this.model.lensOf(this.model.get(id));
      if (home === this.state.lens || !this.views.some((lens) => lens.id === home)) return;
      this.state.selected = id;
      this.setLens(home, true, id);
      if (!this.shows(id)) this.state.selected = null;
    }
    const held = this.state.selected;
    this.state.selected = id && this.shows(id) ? id : null;
    this.current?.chosen?.(); // a choice made through the page: what a view holds back as the page opens (see openedWith) waits no longer
    this.current?.setSelection(this.state.selected);
    // Letting go of everything also lets go of what a view has open (a family of proteins).
    if (!this.state.selected) this.current?.letGo?.(held);
    if (fly && this.state.selected) this.current?.focus(this.state.selected);
    else if (pressed && this.state.selected) this.current?.pressed?.(this.state.selected, held); // in the picture: a view may go to it (Machines)
    if (this.state.selected && this.state.indexOpen && isPhone(this.offsetWidth)) this.toggleIndex(false);
    this.renderPanel();
    this.renderIndex();
    // On the landing a card's detail has an address of its own (writeAddress).
    if (this.state.lens === "experiments" && this.state.landing && held !== this.state.selected && (held?.startsWith(CARD) || this.state.selected?.startsWith(CARD))) this.writeAddress({ select: this.state.selected?.startsWith(CARD) ? this.state.selected : null });
    this.dispatchEvent(new CustomEvent("cells-selected", { detail: { id: this.state.selected }, bubbles: true, composed: true }));
  }

  setIsolate(status) {
    this.state.isolate = status || null;
    this.current?.setIsolate(this.state.isolate);
    this.renderLegend();
  }

  /** A model system can link to its organism's separately sourced catalogue. */
  proteinAtlasId() {
    const id = modelSystemOf(this.model?.raw, this.state.model)?.view?.protein_atlas;
    return this.model.raw.proteins?.shelves?.some(shelf => shelf.id === id) ? id : this.state.species;
  }

  /** The Machines lens can use a model system's associated organism bench. */
  lensSpecies(lens = this.state.lens) {
    if (lens === "machines") {
      const bench = modelSystemOf(this.model?.raw, this.state.model)?.view?.machine_bench;
      if (this.model.raw.catalogue?.benches?.[bench]) return bench;
    }
    return this.state.species;
  }

  /** The species the page can show: the scene's species, or the atlases of a scene that names none. */
  speciesChoices() {
    const species = this.model?.raw.species || [];
    return (species.length ? species : this.model?.raw.proteins?.atlases || []).map((item) => item.id);
  }

  /**
   * Show another species, in every view that depends on one: the levels and the cell of the
   * cell view, and the species' side of the protein atlas. The choice is kept while the page is open.
   */
  setSpecies(id) {
    if (!this.speciesChoices().includes(id) || id === this.state.species) return;
    this.state.stage = null; // a life stage is a species' own: another species opens on its own
    this.state.species = this.state.atlas = id;
    this.dataset.species = this.dataset.atlas = id;
    for (const [key, lens] of this.lenses) {
      lens.setSpecies?.(this.lensSpecies(key));
      lens.setAtlas?.(key === "proteins" ? this.proteinAtlasId() : id);
    }
    // What the panel says of the species follows the species; a part that has no place in the
    // species now shown is no longer selected.
    if (this.state.selected?.startsWith("species:")) this.state.selected = `species:${id}`;
    if (this.state.selected && !this.shows(this.state.selected)) this.state.selected = null;
    this.current?.setSelection(this.state.selected);
    this.renderChrome();
    this.renderPanel();
    this.stage?.invalidate();
    this.dispatchEvent(new CustomEvent("cells-species", { detail: { id }, bubbles: true, composed: true }));
    this.dispatchEvent(new CustomEvent("cells-atlas", { detail: { id }, bubbles: true, composed: true }));
  }

  /** The same, under the name the protein atlas first gave it. */
  setAtlas(id) {
    this.setSpecies(id);
  }

  /**
   * The Experiments tab shows a model system's own view in its place (`id`, the entry's: GARD's pair, its levels, its clock,
   * its panels), opened from the tab's list, which stands at the head of its card; null shows the tab's runs again, and `run`
   * one of them where the run shown is of another experiment. The species switch, the first tab and the address's `entry=`
   * are the switch's, and stay as they are.
   */
  showExample(id, { run = null } = {}) {
    const example = (id && this.replays.doors.some((item) => item.entry === id) && modelSystemOf(this.model?.raw, id)?.id) || null;
    if (example !== this.state.example || this.state.part || this.state.package || this.state.landing) {
      this.state.example = example;
      this.state.part = null; // a part shown gives the tab back too
      this.state.package = null;
      this.state.landing = false;
      if (this.state.lens === "experiments") this.setLens("experiments");
    }
    const lens = this.current, shown = lens?.catalogue?.byId.get(lens.runId);
    if (!example && run && lens?.show && shown?.experiment !== lens.catalogue.byId.get(run)?.experiment) lens.show(run);
  }

  /** A part of an example in the Experiments tab's place (src/lenses/tissue_line.js), opened from the example's card; null gives the tab back. */
  showPart(id) {
    const part = isPart(this.model?.raw?.replays, id) ? id : null;
    if (part === this.state.part && !this.state.example && !this.state.package && !this.state.landing) return;
    this.state.example = null;
    this.state.package = null;
    this.state.part = part;
    this.state.landing = false;
    if (this.state.selected && !this.current?.has?.(this.state.selected)) this.state.selected = null;
    if (this.state.lens === "experiments") this.setLens("experiments");
  }

  // ------------------------------------------------------------ the spatial replay's play packages (src/lenses/spatial.js)

  // Three kinds of page (docs/HOSTING_AND_API.md, section 11; pageKind): the local server's page (localPage), which
  // offers a folder of this machine and plays a package marked private; a site's public page, which plays the packages
  // staged with its release (packagesBase) and refuses a private one; and an unlisted experiment's page, which plays the
  // one package at its own address (unlistedPackage), private or not, and lists nothing. A page with no host profile and
  // no word of a local server (the artifact's) has no package.

  /** Which kind of page this is: "local", "public", "unlisted", or null (the artifact's page, a file on disk: no package). */
  pageKind() {
    if (this.localPage()) return "local";
    if (this.host.format === null) return null;
    return this.host.kind === "unlisted" ? "unlisted" : "public";
  }

  /**
   * On an unlisted experiment's page, the package at its own address (`/experiments/<UUID>/package/`, read from the page's
   * own path, held to the form of a version 4 UUID in lower case), as `showPackage` takes it; null on any other page, and
   * where the path is not in that form. Its id is the page's: no word of the address names it.
   */
  unlistedPackage() {
    if (this.pageKind() !== "unlisted") return null;
    const id = unlistedIdOf(location.pathname);
    if (!id) return null;
    const base = `/experiments/${id}/package`;
    const fetches = new FetchWaits({ base });
    return { id: "unlisted", name: "An unlisted experiment", resolver: httpResolver(base, { fetch: fetches.fetch }), fetches, unlisted: true };
  }

  /**
   * Whether this page is its own local server's (tools/serve.mjs says so in the page's head) and no site's: a page that
   * carries a host profile (src/core/host.js, a release's) is never local, whatever its head says, so that a local
   * server's word written into a release cannot turn the public page into a local one.
   */
  localPage() {
    if (this.host.format !== null || this.host.problem !== null) return false;
    return Boolean(this.ownerDocument.querySelector('meta[name="cells-packages"]')?.content);
  }

  /**
   * Where this page's play packages are, or null: on a local page, where its server keeps them (its head says so); on a
   * site's release, the folder its host profile names (`packages/`, relative to the page, which its base address sends
   * into the release's own folder from the root page too); on any other page (the artifact's) none, and none is offered.
   */
  packagesBase() {
    if (this.localPage()) {
      const base = this.ownerDocument.querySelector('meta[name="cells-packages"]').content;
      return `${base.replace(/\/+$/, "")}/`;
    }
    return this.pageKind() === "public" ? (this.host.packages ?? null) : null;
  }

  /**
   * A package this page has, by its folder's name, as `showPackage` takes it; null where the page has none or the name is
   * not a folder's. On a site's release, its files are read only where the release's own list names it: a package it does
   * not carry is refused in words as it is read (the view shows them), never fetched. Where the release keeps the package
   * in the site's store, its files are fetched from there: its address is the files block's for `packages/<id>/`
   * (src/core/files.js), and else beside the page as before. Its files are named by their paths inside the package all the
   * same (the card's words of a file waited for among them). `keep` is the package's keep of its data files, or null.
   */
  pagePackage(id, title = null) {
    const base = this.packagesBase();
    if (!(base && /^[A-Za-z0-9]+([._-][A-Za-z0-9]+)*$/.test(id || ""))) return null;
    const folder = `${base}${id}/`, at = addressOf(folder, this.files), keep = this.keepFor(folder);
    // Its files fetched by the view's own fetch: one that does not arrive is tried again and waited for, never taken for a
    // file that is not there (src/lenses/spatial_fetch.js); the lens says each wait on its card.
    const fetches = new FetchWaits({ base: at });
    const resolver = httpResolver(at, { fetch: fetches.fetch, keep });
    return { id, name: title || id, resolver: this.localPage() ? resolver : this.stagedOnly(id, resolver, fetches), fetches, keep };
  }

  /**
   * The keep of a package's data files in this browser (src/lenses/spatial_keep.js), for the package at `folder`: on a
   * site's public page alone, and only for a package its files block names by its own entry (`packages/<id>/`), whose hash
   * names the keep. Null on every other page (an unlisted page, a local page, the artifact's), for a package with no entry
   * (a release staged before the store), and where the browser has no Cache Storage.
   */
  keepFor(folder) {
    if (this.pageKind() !== "public") return null;
    const entry = entryOf(folder, this.files);
    return entry?.key === folder ? packageKeep(entry.hash) : null;
  }

  /**
   * Whether a keep can stand on this page, as About says what is kept and offers to forget it (src/ui/about.js,
   * KeptPart): a site's public page whose files block was read, in a browser with Cache Storage. Telling asks Cache
   * Storage nothing. False on every other page: an unlisted page, a local page, the artifact's, a release staged before
   * the store.
   */
  keepsHere() {
    return this.pageKind() === "public" && this.files?.files instanceof Map && this.files.files.size > 0 && keepStorage() !== null;
  }

  /**
   * A site's resolver of one package that reads nothing of a package the release's list does not name. The list is asked
   * for through the package's own waits (`fetches`): one that did not arrive is tried again and waited for, said on the
   * card, as any file of the package is (src/lenses/spatial_fetch.js), and never taken for a list that is not there. It
   * hands on the resolver's keep (`keeps` and `kept`, which the reader's array store calls once it has held a data file to
   * its digest).
   */
  stagedOnly(id, resolver, fetches = null) {
    let asking = null; // the list on its way, for the reads that come meanwhile
    const list = () => (asking ??= this.pagePackagesRead(fetches).finally(() => (asking = null)));
    return {
      kind: resolver.kind,
      keeps: resolver.keeps,
      kept: (digest, buffer) => resolver.kept(digest, buffer),
      read: async (file, options) => {
        const listed = await list();
        if (!listed.read) throw new ReplayProblem("path.missing", `This page's list of its packages (${this.packagesBase()}index.json) could not be read, so “${id}” is not opened: load the page again.`, file);
        if (!listed.packages.some((item) => item.id === id)) throw new ReplayProblem("path.missing", `This page carries no package “${id}”: it plays only the packages published with it${listed.packages.length ? ` (${listed.packages.map((item) => `“${item.id}”`).join(", ")})` : ""}.`, file);
        return resolver.read(file, options);
      },
    };
  }

  /** The packages this page has, for the landing's list: [{ id, title, level, example }]; none where it cannot say. */
  async pagePackages(waits = null) {
    return (await this.pagePackagesRead(waits)).packages;
  }

  /**
   * The list of this page's packages as read: { read, packages }, `read` false where it could not be read. A release's
   * list never changes, so once read it is kept for the page's life; one that could not be read is asked for again next
   * time. A local server's is asked for each time (its folder changes as a package is made). `waits` (a FetchWaits,
   * src/lenses/spatial_fetch.js) tries a list that did not arrive again and waits for it; it is the asker's own, so a list
   * on its way is never shared between askers: letting go of one ends its asking alone, in an abort.
   */
  async pagePackagesRead(waits = null) {
    const base = this.packagesBase();
    if (!base) return { read: true, packages: [] };
    if (this.packagesListed?.base === base) return this.packagesListed.list;
    // The release's list stays beside its page (the files block gives it no entry): its address is the block's all the same.
    const address = addressOf(`${base}index.json`, this.files), init = { cache: "no-store" };
    let listed = null;
    try {
      const response = await (waits ? waits.fetch(address, init, "The page's list of replays") : fetch(address, init));
      // Read as bytes: so an abort reaches here as the abort it is (`Arriving`, src/lenses/spatial_fetch.js).
      if (response.ok) listed = JSON.parse(new TextDecoder().decode(await response.arrayBuffer()));
    } catch (error) {
      if (error?.name === "AbortError") throw error;
    }
    const list = Array.isArray(listed?.packages) ? { read: true, packages: listed.packages } : { read: false, packages: [] };
    if (list.read && !this.localPage()) this.packagesListed = { base, list };
    return list;
  }

  /** A package from a folder the visitor chose (the files a folder input lists), as `showPackage` takes it; null where the folder holds no manifest. */
  folderPackage(list) {
    const files = filesOfFolder(list, MANIFEST_FILE);
    if (!files.size) return null;
    this.foldersOpened = (this.foldersOpened || 0) + 1;
    return { id: `folder-${this.foldersOpened}`, name: "A folder from this machine", resolver: filesResolver(files) };
  }

  /** A play package in the Experiments tab's place, opened from the landing's list on a local page; null gives the landing back. */
  showPackage(pack) {
    if (!pack) return this.showLanding();
    const was = this.state.package;
    this.state.package = pack;
    this.state.example = null;
    this.state.part = null;
    this.state.landing = false;
    this.state.selected = null;
    this.setLens("experiments", true);
    if (was && was.id !== pack.id) this.dropPackage(was);
    this.writeAddress({ select: null, views: true });
  }

  /** Let a package's view go, with the arrays it holds. */
  dropPackage(pack) {
    const key = `package:${pack.id}`, lens = this.lenses.get(key);
    if (!lens || lens === this.current) return;
    lens.dispose?.();
    this.lenses.delete(key);
  }

  // ------------------------------------------------------------ the Experiments tab's landing (src/ui/landing.js)

  /** The landing, made once: its page of cards stands over the stage, under the bar and the panel. */
  landingLens() {
    if (this.landingView) return this.landingView;
    const raw = this.model.raw;
    const view = new LandingLens({
      replays: raw.replays,
      // The cards are of the first path's experiments: a page that carries none of its runs fetches and shows no card.
      cards: firstPath(raw),
      open: (opened, card) => this.openCard(opened, card),
      choose: (id) => this.select(id),
      openLens: (lens) => {
        this.select(null);
        this.setLens(lens, true);
      },
      sourceUrl: (source) => this.model.sourceUrl(source),
      // A card's part on the Engine map: a door into the view that holds it, where the scene has it.
      door: (part) => {
        const entity = this.model.get(part), lens = entity ? this.model.lensOf(entity) : null;
        const view_ = this.views.find((item) => item.id === lens);
        return view_ ? { lens, select: part, label: lens === "engine" ? "Its part on the Engine map" : `Its part in the ${view_.label} tab` } : null;
      },
      statuses: new Set((raw.statuses || []).map((status) => status.id)),
      lensLabel: (lens) => this.views.find((item) => item.id === lens)?.label || null,
      // On a page its own server serves (never a published one), the play packages that server keeps, and a folder of this machine.
      local: this.localPage() && this.stage ? { list: () => this.pagePackages(), open: (item) => this.showPackage(this.pagePackage(item.id, item.title)), folder: (list) => this.folderPackage(list), show: (pack) => this.showPackage(pack) } : null,
      // On a site's release, the packages published with it, and nothing to open besides (no folder, no address of a package).
      staged: this.pageKind() === "public" && this.packagesBase() && this.stage ? { list: (waits) => this.pagePackages(waits), open: (item) => this.showPackage(this.pagePackage(item.id, item.title)) } : null,
      // On an unlisted experiment's page, what it is, and its one experiment to open again; nothing listed.
      unlisted: this.pageKind() === "unlisted" ? { open: this.unlistedPackage() && this.stage ? () => this.showPackage(this.unlistedPackage()) : null } : null,
    });
    view.onChrome = () => this.current === view && this.renderChrome();
    view.onPanel = () => this.current === view && (this.renderIndex(), this.renderPanel());
    view.setTheme(this.stage?.palette ? Boolean(this.stage.palette.dark) : getComputedStyle(this).getPropertyValue("--is-dark").trim() === "1");
    this.frame.insertBefore(view.box, this.hint); // after the bar: under it, and after it for the keyboard
    this.landingView = view;
    return view;
  }

  /** A replay's card pressed on the landing: the view that exists for it, as the tab opens it (src/replay/landing.js, opensOf). */
  openCard(opened, card = null) {
    if (!opened) return;
    this.openedCard = card?.id || null;
    this.state.landing = false;
    this.state.example = opened.example || null;
    this.state.part = opened.part || null;
    this.state.package = null;
    this.state.selected = null;
    this.setLens("experiments", true);
    if (opened.run) this.current?.show?.(opened.run);
    // The view's own address (run=, part=, example=) is not written: a view may change what it shows by its own controls.
    this.writeAddress({ select: null, views: true });
  }

  /** Back to all experiments (the control under the bar, or the tab pressed again): the landing, where it was left. */
  showLanding() {
    if (this.state.landing && this.state.lens === "experiments") return;
    this.state.landing = true;
    this.state.example = null;
    this.state.part = null;
    const left = this.state.package;
    this.state.package = null;
    this.state.selected = null;
    this.setLens("experiments", true);
    if (left) this.dropPackage(left);
    // A run left for the landing lets its drawing go; the runs it keeps (ReplayLens.keep) stay for the way back to it.
    for (const lens of this.lenses.values()) lens.rest?.();
    this.writeAddress({ select: null, views: true });
    // The keyboard comes back to the card it left from, its band open first.
    this.landingView?.returnTo(this.openedCard);
  }

  /** Read both published forms. A recognised tab fragment is the most recent choice on older links that carry both. */
  addressLens() {
    const url = new URL(location.href);
    return [url.hash.slice(1), url.searchParams.get("lens")].find((id) => this.views.some((view) => view.id === id));
  }

  /**
   * The page's own address follows the landing's own state, as it follows the switch's entry (writeEntry): a card's detail
   * is `select=card:<id>`, written as it opens and taken away as it closes or the tab is left; going back to the landing,
   * or opening a view from a card, takes away what an address of a view left in it (run=, part=, example=, time=, …). The
   * tab writes its name as a fragment and retires an earlier lens query. A view opened from a card writes no address of its
   * own (a view changes what it shows by its own controls). In a frame that keeps its address (a published artifact's)
   * nothing is written and nothing breaks; there only the outer link's #name reaches the page, read as a view's id alone.
   */
  writeAddress({ lens, select = undefined, views = false, laws, own = null } = {}) {
    try {
      const url = new URL(location.href);
      if (lens) {
        url.searchParams.delete("lens");
        url.hash = lens;
      }
      if (views) for (const key of VIEW_WORDS) url.searchParams.delete(key);
      // A view's own keys (a play package's `body` and `charts`): set where the view gives a value, taken away where it gives
      // none, left where it says nothing; a way back to the landing takes them away with the rest of a view's address.
      if (views) url.searchParams.delete("charts");
      for (const [key, value] of Object.entries(own || {})) {
        if (value === undefined) continue;
        if (value) url.searchParams.set(key, value);
        else url.searchParams.delete(key);
      }
      if (lens && lens !== "laws") for (const key of ["lawModel", "lawFamily", "lawOrigin", "lawWhere", "lawRelation", "lawTrail", "trace", "compare"]) url.searchParams.delete(key);
      if (laws) {
        if (["declared", "design", "all"].includes(url.searchParams.get("show"))) url.searchParams.delete("show");
        for (const [key, value] of Object.entries(laws)) {
          if (value) url.searchParams.set(key, value);
          else url.searchParams.delete(key);
        }
      }
      if (select === null || (views && !select)) url.searchParams.delete("select");
      else if (select) url.searchParams.set("select", select);
      history.replaceState(null, "", url);
    } catch {
      // A frame that keeps its address: the choice holds while the page is open.
      if (lens && location.hash.slice(1) !== lens) location.hash = lens;
    }
  }

  /**
   * A link to a play package's view as it stands (spatial_link.js, linkWords): this page's address with every word of a
   * view and the camera's taken away and `own`'s set, where each gives a value. Nothing is written into the page's own
   * address. Returns the whole address.
   */
  linkAddress(own) {
    const url = new URL(location.href);
    for (const key of [...VIEW_WORDS, "charts", "colour", "select", ...CAMERA_WORDS]) url.searchParams.delete(key);
    for (const [key, value] of Object.entries(own || {})) if (value) url.searchParams.set(key, value);
    return url.href;
  }

  /** The entry of the switch shown, as `setEntry` takes it: a model system, or a species with the cell type chosen of it. */
  entryShown() {
    return this.state.model || (this.state.cellType ? `${this.state.species}.${this.state.cellType}` : this.state.species);
  }

  /**
   * Keep the page's address as it stands as an entry of the browser's history, so that what is written next is a new entry
   * and the browser's back returns here (a visit from a card to the Laws library or the Engine map: `select`'s `visit`).
   * The part chosen and the time it was read at are kept with the entry as well, for a package with no address of its own
   * (a folder of this machine's), and the entry of the switch shown, which a visit to a species' bench changes; `place`: and
   * where the Scope view stood, for a species' life begun there (showLife).
   */
  keepAddress(place) {
    try {
      const player = this.current?.player;
      history.replaceState({ ...(history.state ?? {}), cells: { selected: this.state.selected, time: player ? player.time : null, side: player?.side ?? null, entry: this.entryShown(), ...(place ? { place } : {}) } }, "", location.href);
      history.pushState(null, "", location.href);
      this.keptAddress = true;
    } catch {
      // A frame that keeps its address: no entry is kept, and the visit is made all the same.
    }
  }

  /**
   * A play package's words of the address, told to its view as it is made, before the package is read (each of its
   * setters parks what it asks): at the page's start, and where the browser's back or forward makes a view anew for
   * another package (followAddress), so that the address's words keep a package's hints from being applied there too.
   */
  packageWords(query) {
    // A package's view: the body model its runs' bodies are drawn with (`body=`; absent, the runs' own recorded shapes).
    if (query.get("body")) this.current?.setBody?.(query.get("body"));
    // And the path of one of its parts (`path=`: "sofar" or "whole", with "@<entity>" where it names one; src/lenses/spatial_path.js).
    if (query.get("path")) this.current?.setPath?.(query.get("path"));
    // And a field the runs give by a rule, with how it is drawn (`field=`: src/lenses/spatial_field.js, parseField).
    if (query.get("field")) this.current?.setField?.(query.get("field"));
    // And what the bodies took from a field and gave to it (`exchange=`: src/lenses/spatial_exchange.js, parseExchange).
    if (query.get("exchange")) this.current?.setExchange?.(query.get("exchange"));
    // And every body's trail at once (`trails=`: src/lenses/spatial_trails.js, parseTrails).
    if (query.get("trails")) this.current?.setTrails?.(query.get("trails"));
    // And what was chosen of its populations (`population=`: "lineage" and "of=<quantity>"; src/lenses/spatial_population.js).
    if (query.get("population")) this.current?.setPopulation?.(query.get("population"));
    // A play package's charts (src/lenses/spatial_workbench.js): `charts=`, in the grammar of src/charts/request.js.
    if (query.get("charts")) this.current?.setCharts?.(query.get("charts"));
    // And the comparison it states that is shown (`compare=<comparison id>`), its arms in one space (`space=one`; src/lenses/spatial_compare.js).
    if (query.get("compare")) this.current?.setComparison?.(query.get("compare"));
    if (query.get("space")) this.current?.setSpace?.(query.get("space"));
    // And the runs shown where no other word gives them (`runs=<id>[,<id>]`), and the part kept in the middle
    // (`centre=<entity id>`, or `origin` for none; src/lenses/spatial_link.js).
    if (query.get("runs")) this.current?.setRuns?.(query.get("runs"));
    if (query.get("centre")) this.current?.setCentre?.(query.get("centre"));
    // And how it is first shown: `opening=viewer` asks for the viewer's own opening, whatever the package's hints suggest;
    // and whether the address states the camera, which a hint's camera preset then leaves as it is (spatial_hints.js).
    // The camera's words are told as numbers (`target` and `up` as three each; a word that is no number is not told): a
    // view fitted once its runs are built takes them up then (spatial.js, fit). And whether it chooses a part (`select`,
    // chosen once the runs are read), which a hint's part then leaves as it is.
    // And whether the camera's picture is drawn into the room the cards leave (`picture=room`, beside the camera's words).
    this.current?.setOpening?.(query.get("opening"), { camera: cameraOf((key) => query.get(key)), select: Boolean(query.get("select")), picture: query.get("picture") });
  }

  /**
   * Show what an entry of this page's own history names, after the browser's back or forward between two of them
   * (keepAddress): the entry of the switch shown, its view, the package its view plays, the time that view was read at and
   * its side, and the part chosen. What the entry kept as it was left comes first (the playhead's own time then, which a
   * run played before the visit has not written to the address), else what the address says (`entry`, `time`, `side`,
   * `select`; the view shown again writes its own address over what was kept, and an address that names no entry is of
   * the entry the page opened on). Read once, before anything is shown; the view shown again writes its own address as
   * the part is chosen.
   * Only once this page has kept an entry of its own: a change of the fragment alone (a frame that keeps its address
   * writes one) is the hash's, as before.
   */
  followAddress() {
    this.lenses.get("cell")?.living?.heed();
    const life = lifeIn(location.search), turned = life !== lifeAsked(), place = history.state?.cells?.place ?? null; // a species' life, and where the visitor stood before it: also of a page read again since
    if (!this.model || !(this.keptAddress || turned || place)) return;
    const query = new URLSearchParams(location.search), kept = history.state?.cells ?? null;
    if (turned) askLife(life);
    const lens = this.addressLens() || (place ? "cell" : this.state.lens), select = kept ? kept.selected : query.get("select");
    const time = kept ? kept.time : query.get("time") !== null ? Number(query.get("time")) : null, side = (kept ? kept.side : query.get("side")) === "before" ? "before" : "at";
    const named = this.pageKind() === "unlisted" ? null : query.get("package"), pack = named && named !== this.state.package?.id ? this.pagePackage(named) : null;
    // The entry of the switch it showed (a visit to a species' bench of machines shows another), before its view: what it
    // kept, else what its address names, else the one the page opened on (an address of this page that names none was
    // written before the switch was ever chosen, which writes one).
    const entered = query.get("entry") || query.get("species") || query.get("atlas");
    const entry = (kept?.entry ?? (entered ? (query.get("cell") && !entered.includes(".") ? `${entered}.${query.get("cell")}` : entered) : this.openingEntry)) ?? null;
    if (entry && entry !== this.entryShown()) this.setEntry(entry);
    if (pack) Object.assign(this.state, { package: pack, example: null, part: null, landing: false });
    if (pack || lens !== this.state.lens) this.setLens(lens);
    // A view made anew for another package takes the entry's own words of it, as at the page's start (its colour too).
    if (pack && this.current?.id === "spatial") {
      if (query.get("colour")) this.current.setColourBy?.(query.get("colour"));
      this.packageWords(query);
    }
    if (time !== null && Number.isFinite(time) && this.current?.id === "spatial") this.current.seek(time, side);
    const cell = this.lenses.get("cell");
    if (turned) cell?.setLife?.(life, { place, stage: query.get("stage") });
    else if (place && !life) cell?.setPlace?.(place);
    if (turned || place) this.state.stage = query.get("stage");
    this.select(select ?? null);
  }

  /**
   * The species' whole life, drawn as one changing form, begun on the Scope view's strip (it plays) or left there. Either is
   * an entry of its own in the browser's history: its back returns to what stood before (followAddress). The address says
   * `life=1` while it is shown, so that a link given on opens it.
   */
  showLife(on) {
    const cell = this.current, { place } = cell;
    this.keepAddress(place);
    this.select(null);
    askLife(on);
    cell.setLife(on, on ? { play: true, place } : {});
    this.stageChosen(cell.stageShown);
  }

  // ------------------------------------------------------------ the switch's entries (schema/ENTRIES.md)

  /**
   * Show an entry of the switch: a species, as setSpecies does (`<species>.<type>` also chooses
   * a cell type of it), or a model system, which takes the Cell view's place with a view of its
   * own (src/ui/entry_views.js). The other views keep the species last shown.
   */
  setEntry(id, { user = false } = {}) {
    const [speciesId, typeId] = String(id || "").split(".");
    const entry = modelSystemOf(this.model?.raw, id);
    const was = this.state.model;
    if (user && (entry || speciesId !== this.state.species)) askLife(false); // a species' life ends with it: chosen again, it opens as ever
    if (entry) {
      if (was === entry.id) return;
      this.state.model = entry.id;
      this.dataset.entry = entry.id;
    } else {
      if (!this.speciesChoices().includes(speciesId)) return;
      this.state.model = null;
      delete this.dataset.entry;
      // A species' row shows its default cell type; a type's row ("<species>.<type>") that type.
      this.state.cellType = typeId || null;
      this.setSpecies(speciesId);
      this.lenses.get("cell")?.setCellType?.(this.state.cellType);
    }
    this.lenses.get("proteins")?.setAtlas?.(this.proteinAtlasId());
    const machines = this.lenses.get("machines");
    machines?.setSpecies(this.lensSpecies("machines"));
    if (this.current === machines && machines && !machines.has(this.state.selected)) this.state.selected = null;
    this.nameFirstTab();
    if (this.state.selected?.startsWith("model:") || (entry && this.state.selected?.startsWith("species:"))) this.state.selected = entry ? `model:${entry.id}` : null;
    // Shown in the Cell view's place: the view follows the entry (a phone's folded card starts folded in it, as in the next view).
    if ((entry || was) && this.state.lens === "cell" && this.state.viewOpen) this.toggleViewCard(false);
    if ((entry || was) && this.state.lens === "cell") this.setLens("cell");
    else {
      this.renderChrome();
      this.renderPanel();
    }
    if (user) this.writeEntry();
    this.dispatchEvent(new CustomEvent("cells-entry", { detail: { id: entry ? entry.id : speciesId, kind: entry ? "model system" : "species" }, bubbles: true, composed: true }));
  }

  /** The first tab's name: the Cell view's, or the view of the model system shown. */
  nameFirstTab() {
    const button = this.switchBox?.querySelector('[data-lens="cell"]');
    if (!button) return;
    const entry = modelSystemOf(this.model?.raw, this.state.model);
    const name = entry ? entryTab(entry) : this.views.find((lens) => lens.id === "cell");
    button.querySelector(".long").textContent = name.label;
    button.querySelector(".short").textContent = name.short;
    button.setAttribute("aria-label", name.label);
  }

  /**
   * The address names the entry chosen (`entry=`), a cell type that is not its species' default (`cell=`), and a life
   * stage that is not the one the species opens on (`stage=`, schema/SPECIES_STAGES.md).
   */
  writeEntry() {
    try {
      const url = new URL(location.href);
      for (const key of ["entry", "species", "atlas", "cell"]) url.searchParams.delete(key);
      url.searchParams.set("entry", this.state.model || this.state.species);
      const cell = this.lenses.get("cell");
      if (!this.state.model && cell?.cellType && !cell.cellType.own) url.searchParams.set("cell", cell.cellType.id);
      writeStage(url.searchParams, this.state.model ? null : cell?.file, cell?.stageShown);
      if (lifeAsked()) url.searchParams.set("life", "1");
      else url.searchParams.delete("life");
      history.replaceState(null, "", url);
    } catch {
      // A page in a frame that keeps its address: the choice holds while the page is open.
    }
  }

  /** The life stage the species is shown at, where it is not its file's own: from the Scope view, or else as the address asks. */
  stageAt() {
    const cell = this.lenses.get("cell");
    if (cell?.file) return cell.species?.stage || null;
    const file = (this.model?.raw.species || []).find((item) => item.id === this.state.species);
    const asked = file ? stageFromAddress(this.state.stage, file).stage : null;
    return asked ? speciesAt(file, asked)?.stage || null : null;
  }

  /** The visitor chose another life stage on the Scope view's strip: the address and the panel follow it. */
  stageChosen(stage) {
    this.state.stage = stage;
    this.writeEntry();
    if (this.state.selected && !this.shows(this.state.selected)) this.state.selected = null;
    this.renderPanel();
    this.dispatchEvent(new CustomEvent("cells-stage", { detail: { species: this.state.species, stage }, bubbles: true, composed: true }));
  }

  /** A model system's own view, once its runs are read, in place of its card; it is given the calls setLens gives a lens. */
  swapLens(key, view) {
    const card = this.lenses.get(key);
    const both = () => this.current === view && (this.renderChrome(), this.renderPanel());
    view.onChrome = () => this.current === view && this.renderChrome();
    view.onPanel = () => this.current === view && this.renderPanel();
    view.onMode = () => this.current === view && ((this.state.isolate = null), this.state.selected && !this.shows(this.state.selected) && (this.state.selected = null), both());
    view.onOpen = both;
    view.onShown = (shown) => this.current === view && shown && this.select(shown);
    this.lenses.set(key, view);
    if (card?.levelChosen) view.goToScale?.(card.level); // a level chosen on the card (or by the address) holds
    if (this.current !== card) return;
    card.deactivate();
    this.current = view;
    view.setSpecies?.(this.state.species);
    view.activate();
    view.setIsolate?.(null);
    view.setSelection?.(view.has?.(this.state.selected) ? this.state.selected : null);
    if (!this.shows(this.state.selected)) this.state.selected = null;
    both();
    this.stage?.invalidate();
  }

  /**
   * What a view's chrome says, with the page's entries: the switch lists the model systems
   * beside the species, under their headings, and names the model system shown; the Protein
   * atlas says that a model system has no proteins of a species.
   */
  withEntries(chrome) {
    const entry = modelSystemOf(this.model?.raw, this.state.model);
    const base = chrome.view?.species || chrome.card?.species || null;
    // The switch goes where a view shows it, and into the model system's own view in the first tab's place; no other view gains it.
    if (!base && !(entry && chrome.card && this.state.lens === "cell")) return chrome;
    const options = [...(base?.options || (this.model.raw.species || []).map((item) => [item.id, item.label, item.organism])), ...modelSystems(this.model.raw).map((item) => [item.id, item.label, item.is])];
    // A species with more than one cell type: the row of the type shown is the switch's, and a type not the species' own gives its own word.
    const type = !entry && base?.cellTypes?.length > 1 ? base.cellTypes.find((item) => item.id === base.cellType) : null;
    const species = entry ? { ...base, options, active: entry.id, organism: entry.is, plain: entry.plain, modelled: entry.modelled, cellTypes: null, model: true } : { ...base, options, row: type ? `${base.active}.${type.id}` : base.active, ...(type && !type.own && type.modelled ? { modelled: type.modelled } : {}) };
    const out = { ...chrome };
    if (chrome.view?.species) out.view = { ...chrome.view, species };
    if (chrome.card) out.card = { ...chrome.card, species };
    if (entry && this.state.lens === "proteins" && this.proteinAtlasId() === this.state.species) out.caveat = [`${entry.label} is a model system, not an organism: it has no proteins of a species. The atlas shows the units of Cells' law inventory, as for ${this.model.raw.species?.find((item) => item.id === this.state.species)?.label || "the species last shown"}.`, chrome.caveat].filter(Boolean).join(" ");
    // At a life stage that is not its file's own, the Protein atlas and the Machines bench say that they are the organism's.
    const at = !entry ? this.stageAt() : null;
    if (at && (this.state.lens === "proteins" || this.state.lens === "machines")) {
      const file = this.model.raw.species?.find((item) => item.id === this.state.species), name = file?.organism || file?.label || "the species";
      const stage = `${at.label}${at.index && at.system ? ` (${at.system.short} ${at.index})` : ""}`;
      out.caveat = [this.state.lens === "proteins" ? `The atlas holds the proteins of ${name} as an organism: which of them are made at the stage ${stage} is not in its data.` : `The catalogue holds the machines of ${name} as an organism: which of them a cell holds at the stage ${stage} is not in its data.`, chrome.caveat].filter(Boolean).join(" ");
    }
    if (entry && this.state.lens === "machines" && this.lensSpecies() === this.state.species) out.caveat = [`The catalogue shows the machine records for ${this.model.raw.species?.find((item) => item.id === this.state.species)?.label || "the species last shown"}.`, chrome.caveat].filter(Boolean).join(" ");
    return out;
  }

  toggleIndex(force) {
    this.state.indexOpen = force ?? !this.state.indexOpen;
    this.index.hidden = !this.state.indexOpen;
    this.frame.classList.toggle("has-index", !this.index.hidden); // on a wide window the landing's cards leave it room
    this.indexButton.setAttribute("aria-pressed", String(this.state.indexOpen));
    this.renderIndex();
    if (this.state.indexOpen) this.index.querySelector("input")?.focus({ preventScroll: true });
  }

  // ------------------------------------------------------------ rendering the interface

  /**
   * The chrome built once after the next frame is drawn (a read's notification: lens.onChromeSoon): asked for any number of
   * times before then, it is built once; a chrome built meanwhile (renderChrome) takes its place.
   */
  chromeSoon() {
    if (this.chromeLater) return;
    this.chromesAsked = (this.chromesAsked ?? 0) + 1;
    const later = (this.chromeLater = { frame: requestAnimationFrame(() => (later.timer = setTimeout(() => {
      if (this.chromeLater !== later) return;
      this.chromeLater = null;
      this.renderChrome();
    }, 0))) });
  }

  renderChrome() {
    // A chrome asked for soon is this one.
    if (this.chromeLater) {
      cancelAnimationFrame(this.chromeLater.frame);
      clearTimeout(this.chromeLater.timer);
      this.chromeLater = null;
    }
    this.chromesBuilt = (this.chromesBuilt ?? 0) + 1;
    // While a press is held on the species switch, its pill or a row of its list, the chrome waits to be drawn again until the
    // press is let go (start(), above): a button or a row replaced between a press and its release never receives the click.
    // A slow machine draws the chrome again at moments no press foresees: when the look steps down after slow frames
    // (src/core/look.js, through the Cell view), when a view's file arrives late (the Cell view's flux run), or when the page's
    // own font arrives; a press made then was lost (9 December 2026: the list did not open, or a row pressed was not chosen,
    // on a loaded machine). The legend holds its own drawing for a press in the same way (src/ui/legend.js).
    if (this.chromeHeld) {
      this.chromeWaiting = true;
      return;
    }
    this.renderLegend();
    this.renderIndex();
    const chrome = this.withEntries(this.current?.chrome?.() || {});
    // The protein atlas says which of its two drawings is shown; no other view has such a thing.
    if (this.state.lens === "proteins" && this.current?.mode) this.dataset.show = this.current.mode;
    else delete this.dataset.show;
    // A caveat on the picture, or what a view is doing (loading a run, or why it could not).
    const words = chrome.caveat || chrome.status || "";
    // On a phone the protein atlas's caveat stands at the head of the legend's sheet, not over the picture (renderLegend).
    this.frame.classList.toggle("caveat-in-legend", this.caveatInLegend(chrome));
    this.caveat.hidden = !words;
    this.hint.hidden = Boolean(words) || Boolean(chrome.quiet) || !this.stage;
    // A phone is touched, not pointed at: its hint names the touch's own moves (the camera control takes a pinch).
    this.hint.textContent = isPhone(this.offsetWidth) || globalThis.matchMedia?.("(pointer: coarse)").matches ? "Drag to turn · pinch to zoom · tap a part" : "Drag to turn · scroll to zoom · click a part";
    this.caveat.textContent = words;
    this.caveat.classList.toggle("is-status", Boolean(chrome.status));
    // A view whose data has its own date says so in place of the map's.
    this.stamp.textContent = chrome.stamp || this.mapStamp;
    // The protein atlas's trail, search and map of the stack (src/ui/atlas_nav.js), while its own proteins are shown.
    renderAtlasNav(this, this.state.lens === "proteins" ? chrome.nav || null : null);
    renderProteinKey(this, chrome.proteins || null);
    this.renderSpecies(chrome);
    this.viewCard.hidden = !chrome.view && !chrome.card && !chrome.run;
    // The way back to all experiments, in every view the tab opens from its landing.
    const backLabel = this.state.lens === "experiments" && !this.state.landing ? "All experiments" : chrome.back;
    const back = Boolean(backLabel);
    if (back) { this.backButton.lastElementChild.textContent = backLabel; this.backButton.setAttribute("aria-label", backLabel); }
    this.backButton.hidden = !back;
    this.frame.classList.toggle("has-back", back);
    this.frame.classList.toggle("on-landing", this.state.lens === "experiments" && this.state.landing);
    // The picture lies under the page of cards: the keyboard does not stop on it there.
    const onLanding = this.state.lens === "experiments" && this.state.landing;
    this.canvas.tabIndex = onLanding ? -1 : 0;
    // Where no 3D can be drawn, the page's note on it and the list it opens stand over the views, not over the landing's cards.
    if (!this.stage) {
      this.fallback.hidden = onLanding;
      this.index.hidden = onLanding || !this.state.indexOpen;
      this.frame.classList.toggle("has-index", !this.index.hidden);
    }
    if (back) this.frame.style.setProperty("--back-width", `${Math.ceil(this.backButton.getBoundingClientRect().width)}px`);
    this.viewToggle.hidden = this.viewCard.hidden;
    const switches = chrome.view ? [chrome.view.species && !this.speciesInBar ? "species" : null, "colour", (chrome.view.sizes || ["schematic", "real"]).length > 1 && !chrome.view.machine ? "sizes" : null, chrome.view.machine ? "detail" : null].filter(Boolean) : [];
    // On a phone a view's card folds to one line saying what is shown (styles.js .card-folds): the protein atlas's, the Laws
    // library's, a model system's in the Cell view's place. The Cell view's card and a replay's keep their own phone layouts.
    // On a low phone the Cell view's folds too, its line naming the species: open, it lay over half of the cell.
    const low = (this.lowSeen = this.lowPhone());
    this.frame.classList.toggle("card-folds", isPhone(this.offsetWidth) && !chrome.run && (chrome.view ? low : Boolean(chrome.card)));
    // A model system's card in the first tab's place (its own view's, or the card that stands in for it): on a phone it shows its choices.
    const example = this.state.lens === "experiments" && Boolean(this.state.example || this.state.part || this.state.package) && Boolean(chrome.card);
    const modelCard = (this.state.lens === "cell" && Boolean(chrome.card?.species?.model)) || example;
    // Its stamp (a long line of the runs it plays) is shortened clear of the card, the whole line in its title (styles.js).
    this.bar.classList.toggle("tab-example", example);
    // A part of an example draws its pictures up to the bar, so its stamp never drops to a second row over them (styles.js).
    this.bar.classList.toggle("tab-part", example && Boolean(this.state.part));
    this.stamp.title = modelCard ? this.stamp.textContent : "";
    this.frame.classList.toggle("model-card", modelCard);
    // A view whose picture reaches the page's top edge (the origin view's water) gives the bar's words a ground to stand on (styles.js).
    this.frame.classList.toggle("bar-ground", Boolean(this.current?.drawsUnderBar));
    // The folded line says what is shown: the card's heading, and the drawing chosen where there is a choice ("Cells' 48 units"; not "All").
    // A model system's line names it alone, by its own label, whatever its view calls its card (the vesicles' "Vesicle replay"):
    // its packing is the picture's choice, not what is shown.
    const mode = isPhone(this.offsetWidth) && chrome.card?.modes && !chrome.nav && !modelCard && chrome.card.modes.active !== "all" ? chrome.card.modes.options.find(([value]) => value === chrome.card.modes.active)?.[1] : null;
    const entry = this.state.lens === "cell" && chrome.card?.species?.model ? modelSystemOf(this.model?.raw, this.state.model) : example && this.state.example ? modelSystemOf(this.model?.raw, this.state.example) : null;
    const folded = chrome.run ? "Experiment and run" : chrome.view ? switches.join(", ").replace(/, (?=[^,]*$)/, " and ").replace(/^./, (letter) => letter.toUpperCase()) : [entry?.label || chrome.card?.heading, mode].filter(Boolean).join(" · ");
    const choice = low && !chrome.run ? chrome.view?.species : null, named = choice ? switchRows(this.model.raw, choice.options).find((row) => row.id === (choice.row || choice.active))?.label : null;
    this.viewToggle.replaceChildren(h("span", {}, named || folded), h("span", { class: "chevron", "aria-hidden": "true" }));
    this.viewToggle.removeAttribute("aria-label"); // set again by fitFolded where the line had to be shortened
    if (named) this.viewToggle.setAttribute("aria-label", `${named}: ${folded}`);
    this.viewCard.classList.toggle("view-card", Boolean(chrome.card || chrome.run));
    this.viewCard.classList.toggle("run-card", Boolean(chrome.run));
    // A view that plays an example says so in its legend (`legend.example`) and on its picture. Opened on a phone its card
    // may cover the mark on the picture, so the card carries the words itself there (styles.js .view-notice; rule 11 of
    // schema/QUANTITY_LAYERS.md, as the Cell view's card does for an illustrated flux).
    const marked = chrome.card && chrome.legend?.example ? [h("p", { class: "layer-example view-notice", role: "status" }, chrome.legend.example)] : [];
    // (The tab's list of experiments stood at the head of this card until 18 November 2026: the landing is the list now.)
    if (chrome.card) this.viewCard.replaceChildren(...marked, ...this.card(chrome.card));
    if (chrome.run) this.viewCard.replaceChildren(...this.runCard(chrome.run));
    // A sweep's chart beside the picture on a wide window, out of the experiment's card, which the legend leaves little room.
    const sweeps = chrome.run?.sweeps || [], wide = isWide(this.offsetWidth);
    this.sweepCard.hidden = !(sweeps.length && wide);
    this.frame.classList.toggle("has-sweep", !this.sweepCard.hidden);
    if (!this.sweepCard.hidden) this.sweepCard.replaceChildren(...this.sweepsShown(sweeps, (id) => (this.state.selected?.startsWith("run:") ? this.select(`run:${id}`) : this.current.show(id)), chrome.run.units));
    // A replay brings its playhead.
    this.timeline.hidden = !chrome.timeline;
    this.frame.classList.toggle("has-timeline", Boolean(chrome.timeline));
    this.frame.classList.toggle("has-stages", Boolean(chrome.timeline?.onStop)); // a species' life stages (styles.js)
    if (chrome.timeline) this.timeline.bind(chrome.timeline.player, chrome.timeline);
    else this.timeline.unbind?.();
    if (chrome.view) {
      const view = chrome.view, species = view.species;
      const sizes = view.sizes || ["schematic", "real"];
      const width = view.across >= 1 ? `${Number(view.across.toPrecision(1))} µm` : `${Number((view.across * 1000).toPrecision(1))} nm`;
      // The lens may give the words for the cell shown (a bacterium's: a short line, with a link to the panel that says
      // in full what each mode draws of it); else these.
      const own = view.sizeNote;
      const sized =
        own?.text ||
        (view.size === "real"
          ? `Sizes and numbers nearer a real cell, about ${width} across. Dots stand for what is too small to see; counts are indicative.`
          : "Parts are enlarged and few, so each can be seen.");
      // On a narrow window the species switch stands here, at the head of the card.
      const here = species && !this.speciesInBar;
      this.viewCard.replaceChildren(
        ...[
          // Opened over a panel on a phone the card covers the picture's statement: it carries the notice itself, as the legend does (rule 11).
          chrome.flux?.example ? h("p", { class: "layer-example view-notice", role: "status" }, chrome.flux.example) : null,
          here ? this.speciesRow(species) : null,
          here ? h("p", { class: "species-line" }, this.speciesState(species)) : null,
          this.segmented("Colour", [["biology", "Biology"], ["status", "Status"]], view.colour, (value) => this.current.setColourBy(value)),
          sizes.length > 1 && !view.machine ? this.segmented("Sizes", [["schematic", "Schematic"], ["real", "To scale"]], view.size, (value) => this.current.setSizeMode(value)) : null,
          // In a machine's closer view: how much of it is drawn, and what the picture is.
          view.machine ? this.segmented("Detail", view.machine.detail.options.map(([value, label]) => [value, label]), view.machine.detail.active, (value) => this.current.setDetail(value)) : null,
          h("p", { class: "view-note" }, view.machine ? view.machine.note : [sized, own?.open ? [" ", h("button", { class: "link-button", type: "button", onclick: () => this.select(own.open) }, own.more)] : null]),
        ].filter(Boolean)
      );
    }
    // The resting look (core/look.js), where the view shown has one: its switch, and what the page says of it.
    this.renderLook(chrome.view?.look ?? null);
    this.rail.hidden = this.railToggle.hidden = !chrome.rail;
    this.frame.classList.toggle("rail-beside-panel", Boolean(chrome.rail && chrome.railBesidePanel)); // the rail stays beside an open panel (styles.js)
    if (!chrome.rail) this.toggleRail(false);
    if (chrome.rail && chrome.road?.held) for (const button of this.rail.querySelectorAll("[data-stop]")) button.setAttribute("aria-pressed", String(button.dataset.stop === chrome.railActive)); // under a hand on its knob the card is not made anew
    else if (chrome.rail) {
      const held = this.rail.contains(this.shadowRoot.activeElement) ? this.shadowRoot.activeElement : null;
      this.rail.classList.remove("has-road");
      this.rail.replaceChildren(
        h("span", { class: "rail-title" }, chrome.railTitle || "Scale"),
        ...chrome.rail.map((stop) =>
          h(
            "button",
            {
              type: "button",
              dataset: { stop: stop.id },
              "aria-pressed": String(stop.id === chrome.railActive),
              title: stop.title || "",
              onclick: () => {
                this.current.goToScale(stop.id);
                // Folded on a phone, the rail closes once a level is chosen; the focus goes back to its button.
                if (this.state.railOpen) {
                  this.toggleRail(false);
                  this.railToggle.focus({ preventScroll: true });
                }
              },
            },
            stop.label
          )
        ),
        // A species of single cells has no further levels: the rail says so in the species' words.
        ...(chrome.railNote ? [h("p", { class: "rail-note" }, chrome.railNote)] : []),
        // A living cell's motion can be switched off (lenses/cell_living.js).
        ...(chrome.motion ? [h("div", { class: "rail-motion" }, h("button", { type: "button", "aria-pressed": String(chrome.motion.on), "aria-label": "Motion", title: chrome.motion.on ? "Let the picture stand still" : "Let the cell move", onclick: () => chrome.motion.set(!chrome.motion.on) }, `Motion: ${chrome.motion.on ? "on" : "off"}`))] : [])
      );
      chrome.road?.lay(this.rail); // one road through all the levels, with a knob, and its speed (lenses/cell_road.js)
      if (chrome.motion && held) (held.isConnected ? held : held.closest(".rail-motion") && this.rail.querySelector(".rail-motion button"))?.focus({ preventScroll: true }); // a living cell's: the keyboard stays where it was
      const active = chrome.rail.find((stop) => stop.id === chrome.railActive) || chrome.rail[0];
      this.railToggle.replaceChildren(h("span", { class: "seg-label" }, chrome.railTitle || "Scale"), h("span", {}, active?.label || ""), h("span", { class: "chevron", "aria-hidden": "true" }));
      this.railToggle.setAttribute("aria-label", `${chrome.railTitle || "Scale"}: ${active?.label || ""}. Press for the other levels.`);
    }
    // The folded line is fitted once the rail's button beside it has its words.
    this.frame.classList.remove("rail-under");
    if (isPhone(this.offsetWidth)) this.fitFolded(chrome.card?.heading || "");
    this.fitCard();
    this.fitBar();
  }

  /**
   * On a phone the bar keeps to one row, whatever the first tab is called (a model system's view)
   * and whichever font has arrived: where it would wrap, it is squeezed in steps (styles.js,
   * data-squeeze): tighter switches, a smaller name, the name put out of sight (still read out),
   * smaller words, and last the tabs' row scrolls sideways inside the bar, its cut edges fading (decided
   * 17 November 2026, for six tabs on a phone). A wide window is never squeezed.
   */
  fitBar() {
    const bar = this.bar, box = this.switchBox, before = bar.dataset.squeeze || "", kept = box.scrollLeft;
    delete bar.dataset.squeeze;
    if (isPhone(this.offsetWidth)) {
      const oneRow = () => {
        const rects = [...bar.children].filter((element) => !element.hidden && element.getClientRects().length).map((element) => element.getBoundingClientRect()).filter((rect) => rect.width > 1);
        return rects.every((a) => rects.every((b) => a.top < b.bottom - 1 && b.top < a.bottom - 1));
      };
      const steps = ["1", "1 2", "1 2 3", "1 2 3 4", "1 2 3 4 5"];
      for (let step = 0; step < steps.length && !oneRow(); step++) bar.dataset.squeeze = steps[step];
    }
    // The tab of the view shown is brought into sight when the row first scrolls or the window's width changes;
    // otherwise the row keeps where it was (a visitor's own scroll of it holds when the chrome is drawn again).
    if ((bar.dataset.squeeze || "") !== before || this.centredWidth !== this.clientWidth) this.showPressedTab();
    else {
      box.scrollLeft = kept;
      this.fadeTabs();
    }
  }

  /** Where the tabs' row scrolls (a narrow phone): the tab of the view shown stands in the middle of what is seen, and each cut edge fades. */
  showPressedTab() {
    const box = this.switchBox, button = box?.querySelector('[aria-pressed="true"]');
    if (!box) return;
    if (button && box.scrollWidth > box.clientWidth + 1) {
      const b = button.getBoundingClientRect(), r = box.getBoundingClientRect();
      box.scrollLeft += (b.left + b.right) / 2 - (r.left + r.right) / 2;
    }
    this.centredWidth = this.clientWidth;
    this.fadeTabs();
  }

  fadeTabs() {
    const box = this.switchBox, more = box.scrollWidth - box.clientWidth;
    box.style.setProperty("--fade-l", more > 1 && box.scrollLeft > 1 ? "28px" : "0px");
    box.style.setProperty("--fade-r", more > 1 && box.scrollLeft < more - 1 ? "28px" : "0px");
  }

  /**
   * The folded card's line on a phone never cuts a word: where it does not fit it says the heading alone, then fewer of its
   * words. Beside the rail's button (a model system's levels) it keeps 8 px clear of it; where the heading alone would still
   * meet the button, the button steps under the line (styles.js .rail-under), and the line keeps its words.
   */
  fitFolded(heading) {
    const line = this.viewToggle.firstChild;
    if (!line || this.viewToggle.hidden || !this.viewToggle.getClientRects().length) return;
    const rail = !this.railToggle.hidden && this.railToggle.getClientRects().length ? this.railToggle : null;
    const cut = () => line.scrollWidth > line.clientWidth + 1;
    const meets = () => Boolean(rail) && !this.frame.classList.contains("rail-under") && this.viewToggle.getBoundingClientRect().right > rail.getBoundingClientRect().left - 8;
    if (!cut() && !meets()) return;
    const full = line.textContent;
    if (heading && line.textContent !== heading) line.textContent = heading;
    if (meets()) this.frame.classList.add("rail-under");
    const words = line.textContent.split(" ");
    while (cut() && words.length > 1) {
      words.pop();
      line.textContent = `${words.join(" ")}…`;
    }
    if (line.textContent !== full) this.viewToggle.setAttribute("aria-label", full);
  }

  /** Whether this is a phone's window too low for an open card beside the picture (LOW_PHONE). */
  lowPhone() {
    return isPhone(this.offsetWidth) && this.offsetHeight <= LOW_PHONE;
  }

  /** Whether this is a small phone held sideways, whose panel stands at its side (SIDE). */
  sidePanel() {
    return isPhone(this.offsetWidth) && Boolean(globalThis.matchMedia?.(SIDE).matches);
  }

  /** On a phone the protein atlas's caveat, and on a low one or one held sideways every view's (not what a view is doing: loading, or why it could not), stands in the legend's sheet. */
  caveatInLegend(chrome) {
    return (isPhone(this.offsetWidth) ? this.state.lens === "proteins" || this.lowPhone() : this.offsetWidth < 1280 && this.offsetHeight <= SHORT) && Boolean(chrome.caveat) && !chrome.status && !this.legend.hidden;
  }

  /** Open or close the view's card, folded on a phone while a panel is open. */
  toggleViewCard(force) {
    const open = force ?? !this.state.viewOpen, was = this.state.viewOpen;
    this.state.viewOpen = open;
    if (open && this.state.legendOpen && isPhone(this.offsetWidth)) {
      this.state.legendOpen = false;
      this.renderLegend();
    }
    // A phone's folded card and folded rail open under the same band: one opened closes the other.
    if (open && this.state.railOpen && isPhone(this.offsetWidth) && this.frame.classList.contains("card-folds")) this.toggleRail(false);
    this.frame.classList.toggle("view-open", open);
    this.viewToggle.classList.toggle("is-open", open);
    this.viewToggle.setAttribute("aria-expanded", String(open));
    if (open !== Boolean(was)) this.cardsMoved();
  }

  /** Open or close the folded rail of a phone. */
  toggleRail(force) {
    const open = force ?? !this.state.railOpen, was = this.state.railOpen;
    if (open && this.state.viewOpen && isPhone(this.offsetWidth) && this.frame.classList.contains("card-folds")) this.toggleViewCard(false);
    if (open) this.toggleGraphics(false);
    this.state.railOpen = open;
    this.frame.classList.toggle("rail-open", open);
    this.railToggle.classList.toggle("is-open", open);
    this.railToggle.setAttribute("aria-expanded", String(open));
    if (open && this.rail.classList.contains("has-road")) this.current?.living?.knob?.lay(this.rail); // its names have places only now
    if (open !== Boolean(was)) this.cardsMoved();
  }

  /**
   * A card over the picture opened or closed (the folded card, the rail, the legend; only when one did): a view that keeps
   * something clear of the cards (the origin view's example mark) places it again, and a frame is drawn for it though nothing moves.
   */
  cardsMoved() {
    this.current?.cardsMoved?.();
    this.stage?.invalidate();
  }

  /**
   * The species switch: one control for the whole page, shown in every view that depends on
   * the species. On a wide window it stands in the bar; on a narrow one, at the head of the
   * view's card. It takes any number of species.
   */
  renderSpecies(chrome) {
    const species = chrome.view?.species || chrome.card?.species || null;
    // The control is drawn afresh: its list, if open, stays with the new button; with no
    // control left to belong to (another view), it closes. A visitor whose focus was on the
    // button keeps it on the new one: the chrome is drawn again whenever a view has something
    // new to say (a run arrives, a scale is reached), and the keyboard must not lose its place.
    const held = Boolean(this.speciesButton) && this.shadowRoot.activeElement === this.speciesButton;
    this.speciesButton = null;
    queueMicrotask(() => {
      if (this.speciesMenu?.open && !this.speciesButton?.isConnected) this.closeSpecies({ focus: false });
      else if (held && this.speciesButton?.isConnected && this.shadowRoot.activeElement !== this.speciesButton) this.speciesButton.focus({ preventScroll: true });
    });
    this.speciesInBar = Boolean(species) && this.clientWidth >= SPECIES_IN_BAR;
    this.speciesBox.hidden = !this.speciesInBar;
    this.bar.classList.toggle("with-species", this.speciesInBar);
    this.speciesBox.replaceChildren();
    delete this.bar.dataset.tight;
    if (!this.speciesInBar) return;
    // With many species the bar may not hold the switch: it then stands in the card, as on a narrow
    // window. Its place must not change with the species or the view, so it is settled with each
    // statement a species of this scene would show beside it. The end of the bar gives way first
    // (its stamp shortens), so that is measured too: the List button must stay whole.
    const statement = h("button", { class: "species-state", type: "button" });
    // The switch names what it holds: a species, or the model system shown in the first tab's place.
    this.speciesBox.append(h("span", { class: "species-label" }, species.model ? "Model" : "Species"), this.speciesPicker(species), statement);
    const end = this.indexButton.parentElement;
    const words = [...new Set([...(this.model.raw.species || []), ...(this.model.raw.species || []).flatMap((item) => item.cell_types || []), ...modelSystems(this.model.raw)].map((item) => MODELLED[item.modelled?.state] || item.modelled?.state).filter(Boolean))];
    const holds = () =>
      (words.length ? words : [""]).every((word) => {
        statement.textContent = word;
        statement.hidden = !word;
        return this.bar.scrollWidth <= this.bar.clientWidth + 1 && end.scrollWidth <= end.clientWidth + 1;
      });
    // Before the switch gives up its place, the bar is drawn tighter: with the short names of the
    // views and no date (as on a narrower window).
    let fits = false;
    for (const tight of ["", "2"]) {
      this.bar.dataset.tight = tight;
      fits = holds();
      if (fits) break;
    }
    if (!fits) {
      delete this.bar.dataset.tight;
      this.speciesInBar = false;
      this.speciesBox.hidden = true;
      this.bar.classList.remove("with-species");
      this.speciesBox.replaceChildren();
    } else if (species.modelled) statement.replaceWith(this.speciesState(species));
    else statement.remove();
  }

  /**
   * The species switch is a dropdown: one button that names the species in view and opens a
   * list of them. It is a list of the page's own and not the browser's select: each row says
   * three things (the species, its organism, what Cells models of it), the rows stand under
   * headings, and the list keeps the page's look in light and dark, on a phone too. The
   * button is a combobox that owns a listbox: the focus stays on the button while the keys
   * move the list's active row, which is what a screen reader announces.
   */
  speciesPicker(species) {
    const menu = (this.speciesMenu ||= { open: false, active: null, typed: "", typedAt: 0 });
    const sections = switchSections(switchRows(this.model.raw, species.options));
    const rows = sections.flatMap((section) => section.groups.flatMap((group) => group.rows));
    const current = rows.find((row) => row.id === (species.row || species.active)) || rows[0];
    // Every name lies in the button, one over the other, so that its width does not change with the species. The one shown
    // has its whole name as its title: in a phone's card a long one is cut with an ellipsis (styles.js).
    const names = rows.map((row) => h("span", row.id === current.id ? { title: row.label } : { "aria-hidden": "true" }, row.label));
    const button = h(
      "button",
      { class: "species-pick", type: "button", role: "combobox", "aria-haspopup": "listbox", "aria-controls": "species-list", "aria-expanded": String(menu.open), "aria-label": `${current.kind === "model system" ? "Model system" : "Species"}: ${current.label}`, dataset: { speciesPick: current.id } },
      h("span", { class: "species-pick-name" }, names),
      h("span", { class: "species-pick-caret", "aria-hidden": "true" })
    );
    button.addEventListener("click", () => (menu.open ? this.closeSpecies() : this.openSpecies()));
    button.addEventListener("keydown", (event) => this.speciesKey(event));
    this.speciesButton = button;
    this.speciesShown = { sections, rows, active: current.id };
    // Redrawn while its list was open (a file arrived, the window changed): the list stays, under the new button.
    if (menu.open) queueMicrotask(() => menu.open && this.speciesButton === button && this.showSpecies({ focus: true }));
    return button;
  }

  /** The list of species, built once and filled each time it is shown. */
  speciesListbox() {
    if (this.speciesList) return this.speciesList;
    const list = (this.speciesList = h("div", { class: "species-list", role: "listbox", id: "species-list", "aria-label": modelSystems(this.model.raw).length ? "Species and model systems" : "Species", hidden: true }));
    // A press on the list must not take the focus from the button, which holds it while the list is open.
    list.addEventListener("mousedown", (event) => event.preventDefault());
    list.addEventListener("pointermove", (event) => {
      const id = event.target.closest?.("[data-species]")?.dataset.species;
      if (id && id !== this.speciesMenu.active) this.moveSpecies(id, { scroll: false });
    });
    // A row pressed is kept until its click. Should the rows move under a pointer that has not moved (the page's own font
    // arriving during the press lays them out again), the release falls on another row and the click reaches only what the
    // two rows share: the row pressed is the one meant, and it is chosen (9 December 2026, seen on a loaded machine). A
    // pointer that moved to another row before its release chooses nothing, as before.
    list.addEventListener("pointerdown", (event) => {
      const id = event.target.closest?.("[data-species]")?.dataset.species;
      this.speciesPress = id ? { id, x: event.x, y: event.y } : null;
    });
    list.addEventListener("click", (event) => {
      const press = this.speciesPress;
      this.speciesPress = null;
      let id = event.target.closest?.("[data-species]")?.dataset.species;
      if (!id && press && Math.hypot(event.x - press.x, event.y - press.y) <= 8) id = press.id;
      if (id) this.chooseSpecies(id);
    });
    // While the list is open a clear sheet lies over the rest of the page: a press beside the
    // list closes it and does nothing else (it does not also pick the part that lay under it).
    const veil = (this.speciesVeil = h("div", { class: "species-veil", hidden: true }));
    veil.addEventListener("mousedown", (event) => event.preventDefault());
    veil.addEventListener("click", () => this.closeSpecies({ focus: false }));
    this.frame.append(veil, list);
    // A press outside the viewer closes it too, and so does leaving the window.
    this.speciesOutside = (event) => {
      const path = event.composedPath();
      if (!path.includes(this.frame)) this.closeSpecies({ focus: false });
    };
    this.speciesAway = () => this.closeSpecies({ focus: false });
    return list;
  }

  /** Fill the list, put it under the button and mark its active row. */
  showSpecies({ focus = false } = {}) {
    const menu = this.speciesMenu, button = this.speciesButton, shown = this.speciesShown;
    if (!menu || !button?.isConnected || !shown) return;
    const list = this.speciesListbox();
    if (!shown.rows.some((row) => row.id === menu.active)) menu.active = shown.active;
    const option = (row) =>
      h(
        "div",
        { class: `species-option${row.id === menu.active ? " is-active" : ""}${row.kind === "cell type" ? " is-type" : ""}${row.kind === "model system" ? " is-model" : ""}`, role: "option", id: `species-option-${row.id}`, "aria-selected": String(row.id === shown.active), "aria-label": [row.label, row.organism, row.word].filter(Boolean).join(", "), dataset: { species: row.id, atlas: row.id } },
        h("span", { class: "species-option-name" }, row.label),
        row.word ? h("span", { class: "species-option-state", dataset: { state: row.state } }, row.word) : null,
        row.organism ? h("span", { class: "species-option-organism" }, row.organism) : null
      );
    const heading = (name, top) => name ? h("div", { class: `species-group-name${top ? " is-top" : ""}`, "aria-hidden": "true" }, name) : null;
    list.replaceChildren(...shown.sections.map((section) => {
      const nested = section.groups.some((group) => group.name !== section.name);
      return h("div", { class: "species-section", role: "presentation", dataset: { entrySection: section.name } },
        nested ? heading(section.name, true) : null,
        section.groups.map((group) => h("div", {
          class: `species-group${nested ? " species-subgroup" : ""}`,
          role: "group",
          "aria-label": group.name !== section.name ? `${section.name}, ${group.name}` : group.name || "Other species",
        }, nested && group.name === section.name ? null : heading(group.name, !nested), group.rows.map(option))));
    }));
    list.hidden = this.speciesVeil.hidden = false;
    // Under the button, within the frame; as wide as its rows need, and no taller than the room below.
    const frame = this.frame.getBoundingClientRect(), at = button.getBoundingClientRect();
    const width = Math.min(Math.max(at.width, 320), frame.width - 16);
    const top = at.bottom - frame.top + 6;
    list.style.width = `${width}px`;
    list.style.left = `${Math.max(8, Math.min(at.left - frame.left, frame.width - width - 8))}px`;
    list.style.top = `${top}px`;
    list.style.maxHeight = `${Math.max(120, frame.height - top - 12)}px`;
    button.setAttribute("aria-expanded", "true");
    button.setAttribute("aria-activedescendant", `species-option-${menu.active}`);
    list.querySelector(".is-active")?.scrollIntoView({ block: "nearest" });
    if (focus && this.shadowRoot.activeElement !== button) button.focus({ preventScroll: true });
  }

  /** Open the list of species, on the species in view or on the one named. */
  openSpecies(active) {
    const menu = this.speciesMenu;
    if (!menu || !this.speciesButton?.isConnected) return;
    menu.open = true;
    menu.active = active || this.speciesShown.active;
    this.showSpecies({ focus: true });
    window.addEventListener("pointerdown", this.speciesOutside, true);
    window.addEventListener("blur", this.speciesAway);
  }

  /** Close it, choosing nothing. The focus goes back to the button unless the visitor went elsewhere. */
  closeSpecies({ focus = true } = {}) {
    const menu = this.speciesMenu;
    if (!menu?.open) return;
    menu.open = false;
    menu.typed = "";
    if (this.speciesList) this.speciesList.hidden = this.speciesVeil.hidden = true;
    window.removeEventListener("pointerdown", this.speciesOutside, true);
    window.removeEventListener("blur", this.speciesAway);
    const button = this.speciesButton;
    if (!button?.isConnected) return;
    button.setAttribute("aria-expanded", "false");
    button.removeAttribute("aria-activedescendant");
    if (focus) button.focus({ preventScroll: true });
  }

  /** Make another row the active one: what the keys and the pointer move, before anything is chosen. */
  moveSpecies(id, { scroll = true } = {}) {
    const menu = this.speciesMenu, list = this.speciesList;
    if (!menu?.open || !list) return;
    menu.active = id;
    for (const row of list.querySelectorAll("[data-species]")) row.classList.toggle("is-active", row.dataset.species === id);
    this.speciesButton?.setAttribute("aria-activedescendant", `species-option-${id}`);
    if (scroll) list.querySelector(".is-active")?.scrollIntoView({ block: "nearest" });
  }

  /** Show the species chosen. The control is redrawn with it, so the focus is put back on its button. */
  chooseSpecies(id) {
    this.closeSpecies({ focus: false });
    this.setEntry(id, { user: true });
    this.speciesButton?.focus({ preventScroll: true });
  }

  /** The keys of the dropdown: open, move, choose, close, and a letter to go to a species by its name. */
  speciesKey(event) {
    const menu = this.speciesMenu, rows = this.speciesShown?.rows || [], key = event.key;
    if (!menu || !rows.length || event.ctrlKey || event.metaKey || event.altKey) return;
    const at = rows.findIndex((row) => row.id === menu.active);
    const to = (index) => this.moveSpecies(rows[Math.max(0, Math.min(rows.length - 1, index))].id);
    const letter = () => {
      if (key.length !== 1 || key === " ") return false;
      // Letters typed in quick succession spell the start of a name; one letter again goes to the next that begins with it.
      const now = performance.now();
      menu.typed = now - menu.typedAt < 700 ? menu.typed + key.toLowerCase() : key.toLowerCase();
      menu.typedAt = now;
      // By the name the row shows first; by the organism's name only where no row's own name begins so.
      const begins = (text) => (list) => list.find((row) => row && row.label.toLowerCase().startsWith(text)) || list.find((row) => row && row.organism.toLowerCase().startsWith(text));
      const from = menu.open ? at : rows.findIndex((row) => row.id === this.speciesShown.active);
      const ordered = [...rows.slice(from + 1), ...rows.slice(0, from + 1)];
      const found = (menu.typed.length > 1 && begins(menu.typed)([rows[from], ...ordered])) || begins(menu.typed.at(-1))(ordered);
      if (!found) return true;
      if (menu.open) this.moveSpecies(found.id);
      else this.openSpecies(found.id);
      return true;
    };
    if (!menu.open) {
      if (["Enter", " ", "ArrowDown", "ArrowUp", "Home", "End"].includes(key)) {
        event.preventDefault();
        this.openSpecies(key === "Home" ? rows[0].id : key === "End" ? rows.at(-1).id : undefined);
      } else if (letter()) event.preventDefault();
      return;
    }
    if (key === "Escape") {
      // Closing the list is all Escape does here: it does not also let go of what is selected.
      event.preventDefault();
      event.stopPropagation();
      this.closeSpecies();
    } else if (key === "ArrowDown") (event.preventDefault(), to(at + 1));
    else if (key === "ArrowUp") (event.preventDefault(), to(at - 1));
    else if (key === "Home" || key === "PageUp") (event.preventDefault(), to(0));
    else if (key === "End" || key === "PageDown") (event.preventDefault(), to(rows.length - 1));
    else if (key === "Enter" || key === " ") (event.preventDefault(), this.chooseSpecies(menu.active));
    else if (key === "Tab") this.closeSpecies({ focus: false }); // the focus moves on; nothing is chosen
    else if (letter()) event.preventDefault();
  }

  /** The switch as a row of a card. */
  speciesRow(species) {
    return h("div", { class: "seg-row seg-species" }, h("span", { class: "seg-label" }, species.model ? "Model" : "Species"), this.speciesPicker(species));
  }

  /** What Cells models of the species shown, in two or three words; pressing it opens all that is said of the species. */
  speciesState(species) {
    const id = species.model ? `model:${species.active}` : `species:${species.active}`;
    return h(
      "button",
      { class: "species-state", type: "button", dataset: { state: species.modelled.state }, "aria-pressed": String(this.state.selected === id), title: species.modelled.text, onclick: () => (species.model && this.state.lens !== "cell" ? (this.setLens("cell", true), this.select(id)) : this.select(this.state.selected === id ? null : id)) },
      MODELLED[species.modelled.state] || species.modelled.state
    );
  }

  /** A view's own summary: headline numbers, what the data is, and where it came from. */
  card({ heading, species, organism, organismEnd = null, modes, find, notice, open, stats, text, check, marks, choices, method, extra, extraOpen, sources, notCopied, own }) {
    const outside = (url) => /^https:\/\//.test(url || "");
    const read = (date) => (/^\d{4}-\d{2}-\d{2}$/.test(date) ? formatDate(date) : date);
    const lens = this.current;
    // Pressing a button of the card redraws the card, so the focus is put back on the button's successor.
    const again = (selector) => this.viewCard.querySelector(selector)?.focus({ preventScroll: true });
    const choice = marks
      ? h(
          "label",
          { class: "card-marks" },
          h("span", { class: "seg-label" }, marks.label),
          (() => {
            const select = h("select", { id: "cells-mark", class: "run-select", onchange: () => (lens.setMark(select.value), again("#cells-mark")) }, marks.options.map(([value, label]) => h("option", { value, selected: value === marks.active }, label)));
            return select;
          })()
        )
      : null;
    const opened = open
      ? h(
          "p",
          { class: "card-open" },
          h("span", { class: "card-open-name" }, h("span", { class: "seg-label" }, "Open"), ` ${open.label} · ${open.count}`),
          h(
            "button",
            {
              class: "pill-button pill-small",
              type: "button",
              dataset: { close: "open" },
              onclick: () => {
                lens.back();
                if (this.state.selected) this.select(null);
              },
            },
            "Close"
          )
        )
      : null;
    return [
      // Its own title too, for a pointer's rest: a card may hold its head to a few lines (the experiments card: spatial_card.js).
      h("p", { class: "card-title", title: typeof heading === "string" ? heading : null }, heading),
      // A search of what the view draws (the Laws library). Typing may redraw the card: the new field keeps the focus and the caret.
      find
        ? h("input", {
            id: "cells-find",
            class: "run-select card-find",
            type: "search",
            value: find.value || "",
            placeholder: find.placeholder || find.label,
            "aria-label": find.label,
            oninput: (event) => {
              const { value, selectionStart } = event.target;
              lens.setQuery(value);
              const field = this.viewCard.querySelector("#cells-find");
              if (field && field !== event.target) {
                field.focus({ preventScroll: true });
                field.setSelectionRange(selectionStart, selectionStart);
              }
            },
          })
        : null,
      find ? choice : null,
      find ? opened : null,
      // Which species is shown: the page's one switch, here on a narrow window (on a wide one it stands in the bar).
      species && !this.speciesInBar ? this.speciesRow(species) : null,
      // A model system's card (src/lenses/entry_card.js) gives its word under the switch, as the Cell view's card does a species'.
      species?.model && !this.speciesInBar ? h("p", { class: "species-line" }, this.speciesState(species)) : null,
      organism && !organismEnd ? h("p", { class: "card-organism" }, organism) : null,
      // A control a view puts at the right end of that line (the experiments card's "Copy link": spatial_card.js, linkHead),
      // the line's words beside it, its whole words its title; the line alone where the view names no organism.
      organismEnd ? h("p", { class: "card-organism card-organism-end", title: organism || null }, organism ? h("span", { class: "card-organism-words" }, organism) : null, organismEnd) : null,
      // The protein atlas: the units of Cells' law inventory, or the species' own proteins.
      modes
        ? h(
            "div",
            // A view whose detail has more than two levels may ask for them in one row (the Machines catalogue's four).
            { class: modes.oneRow ? "seg seg-wide seg-one-row" : "seg seg-wide", role: "group", "aria-label": modes.label, style: modes.oneRow ? `--seg-count: ${modes.options.length}` : null },
            modes.options.map(([value, label]) =>
              h(
                "button",
                {
                  type: "button",
                  dataset: { show: value },
                  "aria-pressed": String(value === modes.active),
                  onclick: () => {
                    lens.setMode(value, { user: true });
                    again(`[data-show="${value}"]`);
                  },
                },
                label
              )
            )
          )
        : null,
      // What the view is waiting for, could not read, or does not have.
      notice ? h("p", { class: "card-notice", role: "status" }, notice) : null,
      // What stands open (a family of proteins), and the way back (a view with a search has it under the search, above).
      find ? null : opened,
      h("div", { class: "stats" }, stats.map(([value, label]) => h("div", { class: "stat" }, h("b", {}, String(value)), h("span", {}, label)))),
      text ? h("p", { class: "card-text" }, text) : null,
      // What a view adds to its card in its own words (the tissue line's picks), made by the view.
      ...(typeof own === "function" ? own() : []),
      check ? h("p", { class: "card-text" }, check) : null,
      // Which of the proteins' marks the legend's last block lists (a view with a search has it beside the search, above).
      find ? null : choice,
      // A model system's view's other choices (src/ui/entry_views.js, `choices`), each as the marks' choice is.
      ...(choices || []).map((item) => {
        const select = h("select", { class: "run-select", dataset: { choice: item.key }, onchange: () => (item.set(select.value), again(`[data-choice="${item.key}"]`)) }, item.options.map(([value, label]) => h("option", { value, selected: value === item.active }, label)));
        return h("label", { class: "card-marks" }, h("span", { class: "seg-label" }, item.label), select);
      }),
      method?.length ? h("details", {}, h("summary", {}, "How it was made"), h("ul", {}, method.map((line) => h("li", {}, line)))) : null,
      // Proteins of the species that bear on the picture but make none of the units drawn.
      extra?.length
        ? h(
            "details",
            { class: "card-more", open: Boolean(extraOpen) },
            h("summary", {}, `${extra.length} more ${extra.length === 1 ? "protein" : "proteins"}, matched to no unit`),
            h("ul", { class: "card-extra" }, extra.map(listed))
          )
        : null,
      h(
        "details",
        {},
        h("summary", {}, "Sources and licences"),
        h(
          "ul",
          {},
          sources.map((source) => {
            const facts = [source.release ? `Release ${source.release}` : "", source.accessed ? `read ${read(source.accessed)}` : "", source.through ? `through ${source.through}` : "", source.licence].filter(Boolean).join(", ");
            return h(
              "li",
              {},
              outside(source.url) ? h("a", { href: source.url, target: "_blank", rel: "noopener" }, source.name) : h("b", {}, source.name),
              // A source that states its class (permissive, non-commercial, no stated terms) shows it, before its own words.
              source.tag ? [" ", h("span", { class: "tag tag-terms", title: source.tag_title || "" }, source.tag)] : null,
              `: ${[source.holds, facts].filter(Boolean).join(". ")}.${source.cite ? ` Cite: ${source.cite}.` : ""}`
            );
          }),
          notCopied ? h("li", {}, notCopied) : null
        )
      ),
    ].filter(Boolean);
  }

  /** A replay's card: the experiment, its runs, and the class the experiment itself records for the run shown. */
  /**
   * A sweep's chart (replay/sweep.js): the parameter along it, each readout a line of points, the
   * arm shown marked, the experiment's own reference drawn as rings in the summary's words. Each
   * arm is a button over its points: a press, or Enter on it, shows that arm's run. The same
   * numbers stand in a table under it. Nothing is computed from them and nothing is said of how
   * they compare.
   */
  sweepChart(sweep, pick) {
    const write = (value) => (Math.abs(value) >= 1e4 || (Math.abs(value) < 1e-3 && value !== 0) ? value.toExponential(2) : String(Number(value.toPrecision(4))));
    // Drawn as wide as the card gives it (212 px on a phone, 240 on any other window), so that its words are seen at the size
    // they are written; the room at its left is as wide as its longest number.
    const words = (tick) => widthOf(write(tick.value), SMALL), left = Math.ceil(Math.max(...chartOf(sweep).yTicks.map(words))) + 6;
    const chart = chartOf(sweep, { width: isPhone(this.offsetWidth) ? 212 : 240, height: 130, pad: { left, right: 10, top: 10, bottom: 20 } });
    const { inner } = chart;
    const unit = (item) => (item.unit && item.unit !== "1" ? ` (${unitSign(item.unit)})` : "");
    const lines = sweep.readouts.map((readout, line) => {
      const points = chart.points.filter((point) => point.line === line).sort((p, q) => p.x - q.x);
      return svg("g", { class: `sweep-line sweep-line-${line % 4}` }, points.length > 1 ? svg("polyline", { points: points.map((point) => `${point.x},${point.y}`).join(" "), fill: "none" }) : null, points.map((point) => svg("circle", { cx: point.x, cy: point.y, r: sweep.arms[point.arm].active ? 4.6 : 3.2, class: sweep.arms[point.arm].active ? "sweep-point is-shown" : "sweep-point" })));
    });
    const rings = chart.references.map((point) => svg("circle", { cx: point.x, cy: point.y, r: 6, class: `sweep-ref sweep-line-${point.line % 4}` }));
    const shownArm = sweep.arms.find((arm) => arm.active);
    const band = shownArm ? svg("rect", { x: chart.x(shownArm.parameter) - 7, y: inner.top, width: 14, height: inner.bottom - inner.top, class: "sweep-shown" }) : null;
    const axes = [
      svg("line", { x1: inner.left, y1: inner.bottom, x2: inner.right, y2: inner.bottom, class: "sweep-axis" }),
      svg("line", { x1: inner.left, y1: inner.top, x2: inner.left, y2: inner.bottom, class: "sweep-axis" }),
      ...chart.yTicks.map((tick) => svg("text", { x: inner.left - 4, y: tick.at + 4, "text-anchor": "end", class: "sweep-tick" }, write(tick.value))),
      ...wordedTicks(chart.xTicks, (tick) => words(tick) + 4, shownArm?.parameter).map((tick) => svg("text", { x: tick.at, y: inner.bottom + 15, "text-anchor": "middle", class: "sweep-tick" }, write(tick.value))),
    ];
    const picture = svg("svg", { viewBox: `0 0 ${chart.width} ${chart.height}`, class: "sweep-svg", role: "img", "aria-label": `${sweep.label}: ${sweep.readouts.map((readout) => readout.label).join(", ")} against ${sweep.parameter.label}` }, band, ...axes, ...rings, ...lines);
    // A button over each arm's column: the press shows its run; an arm with no packaged run is said so and cannot be pressed.
    const buttons = sweep.arms.map((arm) => {
      const at = chart.x(arm.parameter) / chart.width;
      return h("button", { type: "button", class: "sweep-arm", style: `left: calc(${(at * 100).toFixed(3)}% - 11px); top: ${((inner.top / chart.height) * 100).toFixed(3)}%; height: ${(((inner.bottom - inner.top) / chart.height) * 100).toFixed(3)}%`, "aria-pressed": String(arm.active), "aria-label": armWords(sweep, arm, write), title: armWords(sweep, arm, write), disabled: !arm.run, dataset: { arm: arm.arm }, onclick: () => arm.run && !arm.active && pick(arm.run) });
    });
    const key = h("p", { class: "sweep-key" }, sweep.readouts.map((readout, line) => h("span", { class: "sweep-key-item" }, h("i", { class: `sweep-swatch sweep-line-${line % 4}`, "aria-hidden": "true" }), `${readout.label}${unit(readout)}`)), sweep.reference && chart.references.length ? h("span", { class: "sweep-key-item" }, h("i", { class: "sweep-swatch sweep-ring", "aria-hidden": "true" }), sweep.reference.label) : null);
    const table = tableOf(sweep, write);
    return h(
      "div",
      { class: "sweep", role: "group", "aria-label": sweep.label, dataset: { sweep: sweep.id } },
      h("span", { class: "seg-label" }, sweep.label),
      sweep.plain ? h("p", { class: "card-text" }, sweep.plain) : null,
      h("div", { class: "sweep-chart" }, picture, ...buttons),
      h("p", { class: "sweep-axis-label" }, `${sweep.parameter.label}${unit(sweep.parameter)}${sweep.log ? ", log scale" : ""}`),
      key,
      h("p", { class: "card-text sweep-note" }, `Each point is an arm, as the experiment's summary gives it; the arm shown is marked. Press a point to show that arm.${sweep.reference ? ` Rings: ${sweep.reference.label}, as the summary states it.` : ""}`),
      h(
        "details",
        { class: "run-plain sweep-numbers" },
        h("summary", {}, "The numbers as a table"),
        h("table", { class: "sweep-table" }, h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Arm"), table.head.map((cell) => h("th", { scope: "col" }, cell)))), h("tbody", {}, table.rows.map((row) => h("tr", { class: row.active ? "is-shown" : "" }, h("th", { scope: "row" }, row.arm), row.cells.map((cell) => h("td", {}, cell))))))
      )
    );
  }

  /**
   * An experiment's sweeps: the one that holds the run shown is drawn (or the one the visitor chose, until another run is
   * shown); the others are one press away, a row of their names. With one sweep, its chart alone.
   */
  sweepsShown(sweeps, pick, units = null) {
    if (!sweeps.length) return [];
    const holding = sweeps.find((sweep) => sweep.arms.some((arm) => arm.active)) || sweeps[0];
    const runShown = sweeps.flatMap((sweep) => sweep.arms).find((arm) => arm.active)?.run || null;
    if (this.sweepPicked && this.sweepPicked.run !== runShown) this.sweepPicked = null;
    const shown = sweeps.find((sweep) => sweep.id === this.sweepPicked?.id) || holding;
    // The other sweeps are one press away: a list to choose from, their labels being long.
    const choose = sweeps.length > 1
      ? h("label", { class: "sweep-choose" }, h("span", { class: "seg-label" }, `Sweeps · ${sweeps.length}`), (() => {
          const select = h("select", { class: "run-select", "aria-label": "Sweep", onchange: () => {
            // A sweep chosen shows a run of it: the run shown where it is one of its arms, else its first arm with a run.
            const sweep = sweeps.find((item) => item.id === select.value);
            const arm = sweep?.arms.find((item) => item.active) || sweep?.arms.find((item) => item.run);
            this.sweepPicked = { id: select.value, run: arm?.run || runShown };
            if (arm?.run && !arm.active) pick(arm.run);
            else this.renderChrome();
          } }, sweeps.map((sweep) => h("option", { value: sweep.id, selected: sweep.id === shown.id }, `${sweep.label}${sweep === holding && runShown ? " (the run shown)" : ""}`)));
          return select;
        })())
      : null;
    // Where the experiment's runs state one quantity in other units (two forms of a model), the line that says so stands by the chart.
    return [choose, this.sweepChart(shown, pick), units ? h("p", { class: "card-text run-units" }, units) : null].filter(Boolean);
  }

  runCard({ heading, text, outcome, experiment = null, example = false, development = false, runs, klass, ended, colour, details, sweeps = [], units = null }) {
    const lens = this.current;
    // With a run's details open, the details follow the run picked. From a model system's view or a part in the tab's place, a run is shown here again.
    const pick = (id) => (this.state.example || this.state.part ? this.showExample(null, { run: id }) : this.state.selected?.startsWith("run:") ? this.select(`run:${id}`) : lens.show(id));
    // A fact from the record is drawn as a mark with its words beside it, never as a colour alone.
    // The signs are drawn, not typed, so they do not depend on a font having them.
    const SIGNS = { yes: "M4 7.8l2.4 2.4L11 5.2", no: "M4.6 4.6l5.8 5.8M10.4 4.6l-5.8 5.8", mixed: "M7.5 3.4v5M5 5.9h5M5 11.2h5", none: "M4.6 7.5h5.8" };
    const mark = (kind) => h("span", { class: `mark mark-${kind}`, "aria-hidden": "true" }, svg("svg", { viewBox: "0 0 15 15" }, svg("path", { d: SIGNS[kind] })));
    const found = (item) =>
      item
        ? [
            h("span", { class: "fact", title: item.status }, mark(item.judgedMark), item.judgedLabel),
            item.answer ? h("span", { class: "fact" }, mark(item.answerMark), item.label) : null,
          ]
        : [];
    // The experiment shown, named as what it is: a development run is no experiment, and a sheet of invented numbers is neither.
    // (The tab's list of every experiment stood here until 18 November 2026: the landing is the list now, a press away under the bar.)
    const listPart = [h("p", { class: "eyebrow" }, example ? "Invented numbers" : development ? "Development run" : "Experiment"), h("p", { class: "card-title" }, heading)];
    return [
      ...listPart,
      experimentPaper(this.replays.experiments.get(experiment)?.paper),
      // A part of this experiment (the tumour tissue's line), shown in the tab's place by a press (showPart): under its name and
      // above its runs, so that it is in sight with them.
      ...partDoors(this.model?.raw?.replays, experiment, (id) => this.showPart(id), { root: this.shadowRoot }),
      // The runs, at the head under its name, so that they are in sight: a few are rows to press; many are a
      // list to choose from, grouped by the sweep that holds them, in the sweeps' order.
      h(
        "div",
        { class: "runs", role: "group", "aria-label": "Runs" },
        h("span", { class: "seg-label" }, runs.length === 1 ? "Run" : `Runs · ${runs.length}`),
        runs.length > 8
          ? (() => {
              const option = (run) => h("option", { value: run.id, selected: run.active }, [[run.title, run.sub].filter(Boolean).join(", "), run.klass ? run.klass.toLowerCase() : "", run.early ? "stopped early" : ""].filter(Boolean).join(" · "));
              const left = new Map(runs.map((run) => [run.id, run])), groups = [];
              for (const sweep of sweeps) {
                const held = sweep.arms.map((arm) => left.get(arm.run)).filter(Boolean);
                held.forEach((run) => left.delete(run.id));
                if (held.length) groups.push([sweep.label, held]);
              }
              if (left.size) groups.push([groups.length ? "Other runs" : null, [...left.values()]]);
              const select = h("select", { id: "cells-run", class: "run-select", "aria-label": "Run", onchange: () => pick(select.value) }, groups.map(([label, list]) => (label ? h("optgroup", { label }, list.map(option)) : list.map(option))));
              return select;
            })()
          : runs.map((run) =>
              h(
                "button",
                { class: "run-row", type: "button", "aria-pressed": String(run.active), title: [run.title, run.sub].filter(Boolean).join(", "), onclick: () => pick(run.id) },
                h("span", { class: "run-name" }, run.title),
                h("span", { class: "run-sub" }, [run.sub, run.klass ? `recorded as ${run.klass.toLowerCase()}` : "", run.early ? "stopped early" : ""].filter(Boolean).join(" · "))
              )
            )
      ),
      units ? h("p", { class: "card-text run-units" }, units) : null,
      // An experiment whose summary lists arms with a parameter and readouts: its chart first, where the card opens.
      ...(isPhone(this.offsetWidth) ? this.sweepsShown(sweeps, pick) : []),
      // The first sentence says what the experiment asks; the rest is a click away.
      ...(() => {
        const parts = /^(.*?[.?!])\s+(.+)$/s.exec(text || "");
        if (!parts) return [h("p", { class: "card-text run-plain" }, text)];
        return [h("p", { class: "card-text run-lead" }, parts[1]), h("details", { class: "run-plain" }, h("summary", {}, "How it is done"), h("p", { class: "card-text" }, parts[2]))];
      })(),
      // What the experiment found: whether it was judged, and what the answer was, in the record's words.
      outcome
        ? h(
            "div",
            { class: "found" },
            h("span", { class: "seg-label" }, "What it found"),
            h("p", { class: "found-facts" }, found(outcome)),
            h("details", { class: "run-plain" }, h("summary", {}, outcome.status || "In the record's words"), h("p", { class: "card-text" }, outcome.text))
          )
        : null,
      klass
        ? h(
            "div",
            { class: "run-class" },
            h("p", { class: "run-class-line" }, h("span", { class: "seg-label" }, "Recorded class"), h("span", { class: "chip chip-strong", title: klass.description }, klass.label)),
            // The rule and where the class comes from open on request, so the card stays short.
            h("details", { class: "run-class-note" }, h("summary", {}, "What this class means"), h("p", { class: "card-text" }, [klass.description, klass.note].filter(Boolean).join(" ")))
          )
        : null,
      // How this run ended, in the experiment's plain words, and any refusal the run records. A sheet of invented numbers was not run: its line carries no sign of how a run ended.
      ended?.label ? h("p", { class: "card-text run-ended" }, example ? "" : mark(ended.refusal ? "no" : ended.early ? "mixed" : "yes"), ended.label, ended.refusal ? ` Refused: ${ended.refusal}` : "") : null,
      colour ? this.segmented("Colour", colour.options.map(([value, label]) => [value, label.replace(/^Membrane /, "").replace(/^./, (letter) => letter.toUpperCase())]), colour.active, (value) => lens.setRecord(value)) : null,
      h("div", { class: "run-actions" }, h("button", { class: "pill-button pill-small", type: "button", onclick: () => this.select(details) }, "Run details")),
    ].filter(Boolean);
  }

  /**
   * The view's card and the legend under it. In a wide window they stand in one column at the left that scrolls as one
   * (styles.js, `.cards-left`): each is drawn whole, its own height, the legend at the column's foot where there is room,
   * and where the two are taller than the window the column scrolls, never a box inside it (13 December 2026: held to a
   * least height of its own, a view's card above a long legend stood as a small box with scroll bars of its own, its
   * title, its question and its runs' choice cut). On a phone each keeps its own place (styles.js).
   */
  fitCard() {
    const card = this.viewCard;
    this.placeFoot();
    card.style.maxHeight = "";
    this.liftCards();
    // And again once what the card fills in after it stands (its cells, its lines) has its height: a card that grew back to
    // the height last watched would tell the watcher nothing.
    globalThis.requestAnimationFrame?.(() => this.liftCards());
    if (isPhone(this.offsetWidth)) {
      // On a phone the cards keep their own heights (styles.js); the legend opens upward from where it stands, as far as the bar.
      this.placeSheet();
      return;
    }
    this.legend.style.maxHeight = "";
  }

  /**
   * In a wide window's column (styles.js, .cards-left), the legend's box reaches up behind the card, so that its colour bar,
   * the keys it holds in view and an example's note may stick to the column's foot whatever the card's length:
   * `--cards-lift` is the card's height and the gap under it (nothing where no card stands), `--cards-width` the card's
   * width, which the legend takes, each pinned block's foot its height above the foot (stacked), and `--cards-foot` their
   * height together, above which the column brings what a press goes to. Found again where the card's height changes (a ResizeObserver) and at each fit.
   * One rule for what is pinned at the foot (VIEWER_AND_PACKAGER.md, sections 20.12 to 20.14), in this precedence:
   * - the colour bar's block (section 19.12: what the picture is now, under the scale's title, in view);
   * - the keys whose words stand nowhere else in view (`.legend-item.is-held`: that a shape drawn for context is an
   *   illustration, not recorded by the run, section 9);
   * - the keys whose words the picture's own label says in view (`.is-said`: the viewer's model, section 9, "On the
   *   picture");
   * - a note held (`.legend-note.is-held`, legend.js: one that says a mark standing nowhere else in view; the spatial
   *   replay's note of words the stamp and the picture already say lies in its place: section 20.12, point 6).
   * Each is held only while all of them together take at most PINNED_MOST of the column's height and, where
   * the card marks its choices (`[data-choices]`, the experiments card), leave every choice in view above them with the
   * column at its head; one that would not stays in its place in the legend and scrolls with it (13 December 2026: a
   * conformance package's note was taller than the column and covered the card; 14 December: held keys covered the last
   * choices of a comparison opened by an unlisted link). The kept ones are stacked from the foot in the legend's order.
   */
  liftCards() {
    const column = this.cardsLeft, wide = isWide(this.getBoundingClientRect().width);
    // In the legend's order: the colour bar's block, the keys held in view, a note held (an example's note that is not held
    // lies in its place at the legend's end: 13 December 2026, pinned it covered the experiments card's choices at 813 pixels).
    const pinned = [...this.legend.querySelectorAll(".legend-scale-block, .legend-item.is-held, .legend-note.is-marked.is-held")];
    // In the precedence they are given the room: the bar, the keys said nowhere else, the keys the picture says, a note.
    const rank = (element) => (element.matches(".legend-scale-block") ? 0 : element.matches(".legend-item.is-said") ? 2 : element.matches(".legend-item") ? 1 : 3);
    const ranked = [...pinned].sort((a, b) => rank(a) - rank(b));
    if (!wide) {
      for (const name of ["--cards-lift", "--cards-width", "--cards-foot"]) column.style.removeProperty(name);
      for (const element of pinned) Object.assign(element.style, { bottom: "", position: "" });
      return;
    }
    const card = this.viewCard, shown = !card.hidden && card.getClientRects().length > 0;
    column.style.setProperty("--cards-lift", `${shown ? Math.ceil(card.offsetHeight) + 12 : 0}px`);
    // The legend as wide as the card, so that what is pinned at the foot covers the card's lines whole.
    if (shown) column.style.setProperty("--cards-width", `${card.offsetWidth}px`);
    else column.style.removeProperty("--cards-width");
    // Which are pinned, in the precedence, while they fit: at most six tenths of the column, and no more than lies under the
    // card's last choice (its foot measured with the column at its head, and a gap of 8 pixels).
    const height = new Map(pinned.map((element) => [element, Math.ceil(element.offsetHeight)]));
    const kept = new Set(), choices = shown ? card.querySelector("[data-choices]") : null;
    let room = PINNED_MOST * column.offsetHeight;
    if (choices) room = Math.min(room, column.offsetHeight - (choices.getBoundingClientRect().bottom - column.getBoundingClientRect().top + column.scrollTop) - 8);
    // In the precedence, each while it fits: the first that does not ends what is held, so that nothing is held in the place
    // of one before it (a note then reads under every key above it, section 9).
    for (const element of ranked) {
      const takes = height.get(element) + 1;
      if (takes > room) break;
      kept.add(element);
      room -= takes;
    }
    // Each kept one stacked from the column's foot up, the lowest at the foot itself: a held note's box ends there (its own
    // foot 6 pixels past its box's, the styles', was for a legend that scrolled inside itself; in the column it cut the
    // note's box, 14 December 2026).
    let below = 0;
    for (const element of pinned.reverse()) {
      Object.assign(element.style, { bottom: "", position: kept.has(element) ? "" : "static" });
      if (!kept.has(element)) continue;
      element.style.bottom = `${below}px`;
      below += height.get(element) + 1;
    }
    column.style.setProperty("--cards-foot", `${below + 8}px`);
  }

  /**
   * The height of the timeline at a phone's foot (--strip, styles.js): what stands over it, and what opens, ends there. The tallest
   * it has been in this window while it shows: words that take a second line for a moment as a run plays do not move the rest.
   */
  placeStrip() {
    const tall = this.timeline.offsetHeight, width = this.offsetWidth;
    if (!tall || width !== this.strip?.width) this.strip = { width, tall: 0 };
    if (tall <= this.strip.tall) return;
    this.strip.tall = tall;
    this.frame.style.setProperty("--strip", `${tall}px`);
    if (isPhone(width)) this.placeSheet();
  }

  /**
   * How much of the page's foot a phone's keyboard covers (--keys, styles.js), so that what a search finds ends above it. A page brought
   * nearer by a pinch shows less of itself too, and a browser's own bars come and go: neither is a keyboard.
   */
  placeKeys() {
    const sight = globalThis.visualViewport, near = Math.abs((sight?.scale ?? 1) - 1) > 0.01;
    const covered = sight && !near ? Math.round(this.getBoundingClientRect().bottom - sight.offsetTop - sight.height) : 0, keys = covered > 120;
    this.frame.classList.toggle("has-keys", keys);
    this.frame.style.setProperty("--keys", keys ? `${covered}px` : "0px");
  }

  /**
   * On a phone the panel is a sheet along the bottom. What stands on its top edge (the legend's
   * title, the look's switch, a replay's timeline) is placed by its height (--sheet, styles.js),
   * so that each can still be pressed with the panel open; and the legend, which opens upward,
   * may reach as far as the bar and scrolls within that.
   */
  placeSheet() {
    const narrow = isPhone(this.offsetWidth), open = narrow && !this.panel.hidden;
    const side = this.sidePanel();
    if (open) this.frame.style.setProperty("--sheet", side ? "0px" : `${this.panel.offsetHeight}px`);
    else this.frame.style.removeProperty("--sheet");
    if (!narrow) return;
    if (this.legend.hidden) {
      this.legend.style.maxHeight = "";
      return;
    }
    const origin = this.getBoundingClientRect().top;
    // As far as the bar, or with a panel open (or on a phone held sideways, where it reaches so far) as far as the folded card's button under it, which stands in front.
    const over = [this.bar, (open || side) && !this.viewToggle.hidden ? this.viewToggle : null, side && !this.railToggle.hidden ? this.railToggle : null, this.backButton.hidden ? null : this.backButton].filter(Boolean).map((element) => element.getBoundingClientRect()).filter((rect) => rect.height > 0);
    const bottom = this.legend.getBoundingClientRect().bottom - origin;
    let top = Math.max(...over.map((rect) => rect.bottom)) - origin + 8;
    // What the picture says of itself at its head (that a run is no judged one, that a body's form is an illustration) stays in sight over the opened legend.
    if (this.state.legendOpen)
      for (const label of this.labels?.labels ?? []) {
        if (!label.shown || label.boost < 1000 || !label.element.matches(".label-note")) continue;
        const rect = label.element.getBoundingClientRect();
        if (rect.top - origin < top + WORDS_AT_HEAD && rect.bottom - origin + 8 < top + 2 * WORDS_AT_HEAD) top = Math.max(top, rect.bottom - origin + 8);
      }
    this.legend.style.maxHeight = `${Math.max(56, Math.floor(bottom - top))}px`;
  }

  /** The scale bar's words stand clear of the caveat under the picture: where the two would meet (a panel open beside them, long words), the bar moves up over it. */
  placeFoot() {
    const bar = this.scaleBar;
    bar.style.bottom = "";
    if (bar.hidden || this.caveat.hidden) return;
    const a = bar.getBoundingClientRect(), b = this.caveat.getBoundingClientRect();
    if (!a.width || !a.height || !b.width || !b.height) return;
    if (a.left < b.right && a.right > b.left && a.bottom > b.top - 6 && a.top < b.bottom) bar.style.bottom = `${Math.ceil(this.getBoundingClientRect().bottom - b.top + 8)}px`;
    // The folded graphics' button beside the look's switch, outside the bar's box: where it would meet the caveat, it goes under the bar at the top.
    const pick = this.graphicsPick, c = pick.getBoundingClientRect();
    if (this.graphicsAt === "look" && pick.parentElement !== this.picks && c.width && c.left < b.right + 6 && c.right > b.left && c.bottom > b.top - 6 && c.top < b.bottom) this.movePick(() => this.picks.append(pick));
  }

  segmented(label, options, active, onPick) {
    return h(
      "div",
      { class: "seg-row" },
      h("span", { class: "seg-label" }, label),
      h(
        "div",
        { class: "seg", role: "group", "aria-label": label },
        options.map(([value, text]) => h("button", { type: "button", "aria-pressed": String(value === active), onclick: () => onPick(value) }, text))
      )
    );
  }

  /**
   * The look's switch over the scale bar, with its few words, and over it, where the view has more than one quality level
   * (core/quality.js; they are the Rich look's), the choice of one: side by side here, or folded, beside it or under the bar.
   */
  renderLook(look = this.lookShown) {
    this.lookShown = look;
    const place = (this.graphicsAt = this.graphicsPlace()), graphics = this.graphicsSwitch(place !== "words");
    const card = look && h("div", { class: "look-switch card" }, this.segmented("Look", [["rich", "Rich"], ["plain", "Plain"]], look.active, (value) => this.current.setLook(value)));
    this.movePick((pick) => {
      if (place !== "look" && pick.parentElement !== this.picks) this.picks.append(pick);
      this.lookBox.hidden = !look && !graphics;
      this.lookBox.replaceChildren(
        ...(graphics ? [graphics] : []),
        ...(look ? [place === "look" ? h("div", { class: "look-row" }, pick, card) : card, ...look.notes.map((note) => h("p", { class: typeof note === "string" ? "look-note" : "look-note is-pace" }, note))] : [])
      );
    });
    this.placePace();
  }

  /**
   * A living cell's words on how much time goes by (lenses/cell_living.js, `note`) are one piece of the page that keeps up with the zoom, so they stand in
   * one place at a time: under the look's switch, or, where the window has no room for the look's few words (which styles.js then does not show: a phone held
   * sideways, a low one, beside a phone's panel), at the head of the legend.
   */
  placePace() {
    const words = this.lookShown?.notes.find((note) => typeof note !== "string"), place = words && this.lookBox.querySelector(".is-pace");
    const folded = Boolean(place) && getComputedStyle(place).display === "none";
    if (place && !folded && place.firstChild !== words) place.append(words);
    if (this.legend.setPace(folded ? words : null)) this.liftCards();
  }

  /** Put the folded graphics' button in its place: taken out and put in again, it keeps the keyboard's focus. */
  movePick(put) {
    const pick = this.graphicsPick, held = pick.contains(this.shadowRoot.activeElement) ? this.shadowRoot.activeElement : null;
    put(pick);
    if (held && this.shadowRoot.activeElement !== held) held.focus({ preventScroll: true });
  }

  /**
   * Where the choice of a quality level stands. "words": its four words side by side take 312 pixels over the scale bar, which a
   * window of GRAPHICS_ROOM with no panel has to spare. In a smaller one, or beside a panel, they stood over the picture's names and
   * the strip of stages, and a name that must keep clear of a card is let go (24 December 2026: the loupe's, with the way out of it):
   * there it folds, "bar", under the bar. In a window of GRAPHICS_ROOM.low to .bar the Cell view's names reach up to the bar at the
   * right (in a narrower one they stand on the parts); with no panel it then stands beside the look's switch, "look", whose own room they keep clear of.
   * On a phone held sideways it stands there too: under the bar it lay over the Scale's strip.
   */
  graphicsPlace() {
    const width = this.offsetWidth, panel = this.frame.classList.contains("has-panel");
    if (isPhone(width)) return "words"; // a phone shows neither form (styles.js)
    if (!panel && width >= GRAPHICS_ROOM.width && this.offsetHeight >= GRAPHICS_ROOM.height) return "words";
    return !panel && this.lookShown && width >= (this.offsetHeight <= SHORT ? 800 : GRAPHICS_ROOM.low) && width < GRAPHICS_ROOM.bar ? "look" : "bar";
  }

  /** The choice of a quality level, with what the page says of the one drawn; null where it is folded, and where the view shown has Standard alone. */
  graphicsSwitch(folded) {
    const stage = this.stage, shown = Boolean(stage?.levels && stage.look.rich);
    this.graphicsPick.hidden = !(shown && folded);
    if (this.graphicsPick.hidden) this.toggleGraphics(false);
    if (!shown) return null;
    const { quality } = stage, says = quality.says();
    if (!folded) return h("div", { class: "graphics-switch card" }, this.segmented("Graphics", CHOICES, quality.choice, (word) => this.setQuality(word)), says ? h("p", { class: "graphics-note" }, says) : null);
    const [now, more] = quality.short(), [chosen, drawn] = this.graphicsToggle.children[1].children, note = this.graphicsList.lastChild;
    chosen.textContent = now;
    drawn.textContent = more && ` · ${more}`;
    this.graphicsToggle.classList.toggle("is-noted", quality.noted);
    this.graphicsToggle.title = says ?? "";
    this.graphicsToggle.setAttribute("aria-label", `Graphics: ${now}. ${says ? `${says} ` : ""}Choose a level`);
    for (const button of this.graphicsList.querySelectorAll("button")) button.setAttribute("aria-pressed", String(button.dataset.quality === quality.choice));
    note.textContent = says ?? "";
    note.hidden = !says;
    return null;
  }

  /** Open or close the folded choice of a quality level. Its list lies over the picture for a moment, as the species' does: no name moves for it. */
  toggleGraphics(force) {
    const open = force ?? this.graphicsList.hidden;
    if (open === !this.graphicsList.hidden) return;
    if (open && this.state.railOpen) this.toggleRail(false); // the two lists open side by side under the bar, one at a time
    this.graphicsList.hidden = !open;
    this.graphicsToggle.classList.toggle("is-open", open);
    this.graphicsToggle.setAttribute("aria-expanded", String(open));
  }

  /** The visitor's choice of a quality level: kept for the next visit, and the address's own word, which would win over it there, is taken out. */
  setQuality(word) {
    this.stage.quality.choose(word);
    const url = new URL(location.href);
    if (!url.searchParams.has("quality")) return;
    url.searchParams.delete("quality");
    try {
      history.replaceState(history.state, "", url);
    } catch {
      // A page in a frame that keeps its address.
    }
  }

  /** Panels that labels must not run under, in the viewer's own coordinates. */
  blockedRects() {
    const origin = this.getBoundingClientRect();
    // The bar's switches too (on a narrow window the bar may wrap to a second line), the look's switch over the scale
    // bar (which moves up over the caveat where the two would meet, and on a phone stands on a panel's top edge), and
    // on a phone the folded rail's and view card's buttons.
    const look = this.lookBox.hidden ? null : this.lookBox.querySelector(".look-switch");
    const graphics = this.lookBox.hidden ? null : this.lookBox.querySelector(".graphics-switch");
    // The cards on the left stand in a column that scrolls, and its scrollbar is drawn beside them, over the names:
    // each of the two is kept clear of as far as the column's own edge.
    const column = this.cardsLeft.getBoundingClientRect();
    const inColumn = (element) => element.parentElement === this.cardsLeft && column.width > 0;
    // The look's switch stands on its notes, which the rich look has and the plain look has not, so it stands
    // higher with one look than with the other. On a wide window it is kept clear of from one height with either
    // look, LOOK_ROOM above the foot of its box (the switch and its notes), so that the names stand the same
    // whichever look draws the picture, and none runs under a note below the switch.
    const lookBox = look && isWide(origin.width) ? this.lookBox.getBoundingClientRect() : null;
    // On a small phone held sideways a strip of life stages has the scale bar beside it at the foot, where the picture's lowest names stand.
    const scale = isPhone(this.offsetWidth) && this.offsetHeight <= SHORT && this.frame.classList.contains("has-stages") ? this.scaleText : null;
    return [this.switchBox, this.speciesBox, this.indexButton.parentElement, this.legend, this.viewCard, this.viewToggle, this.backButton, this.rail, this.railToggle, this.graphicsToggle, this.panel, this.index, this.timeline, look, graphics, scale, this.proteins?.toggle, this.proteins?.body, this.atlasNav?.trail, this.atlasNav?.map]
      .filter((element) => element && !element.hidden)
      .map((element) => ({ element, rect: element.getBoundingClientRect(), right: inColumn(element) ? column.right : null }))
      .filter(({ rect }) => rect.width && rect.height)
      .map(({ element, rect, right }) => ({
        left: rect.left - origin.left,
        // The graphics switch stands on the look's box, and is kept clear of from where it stands with the look's most notes.
        top: (element === look && lookBox ? Math.min(rect.top, lookBox.bottom - LOOK_ROOM) : element === graphics && lookBox ? Math.min(rect.top, lookBox.bottom - LOOK_ROOM - rect.height - 4) : rect.top) - origin.top,
        right: Math.max(rect.right, right ?? rect.right) - origin.left,
        bottom: (element === look && lookBox ? Math.max(rect.bottom, lookBox.bottom) : rect.bottom) - origin.top,
      }));
  }

  /** A bar of a round physical length at the distance the camera is looking at. */
  updateScaleBar() {
    const info = this.current?.scaleInfo?.();
    let key = "none", width = 0, text = "";
    if (info?.micronsPerUnit) {
      const { camera, rig, height } = this.stage;
      // The projection's own (core/focal.js): a picture drawn smaller into the room is measured as drawn.
      const pixelsPerMicron = focalOf(camera, height) / rig.distance / info.micronsPerUnit;
      // The longest bar we would draw is 150 pixels: its length and its words by one rule at every zoom (barLength).
      const { microns: length, words: size } = barLength(150 / pixelsPerMicron);
      width = Math.round(length * pixelsPerMicron);
      text = info.note ? `${size} · ${info.note}` : size;
      key = `${width}|${text}`;
    } else if (info?.note) {
      text = info.note;
      key = text;
    }
    if (key === this.scaleKey) return;
    this.scaleKey = key;
    this.scaleBar.hidden = key === "none";
    this.scaleLine.hidden = !width;
    this.scaleLine.style.width = `${width}px`;
    this.scaleText.textContent = text;
    this.placeFoot(); // longer words may now meet the caveat
  }

  /** The legend drawn again, and what it pins at the column's foot placed again: a redraw makes its blocks anew (liftCards). */
  renderLegend() {
    this.drawLegend();
    this.liftCards();
  }

  drawLegend() {
    const chrome = this.current?.chrome?.() || {};
    const base = { isolate: this.state.isolate, open: this.state.legendOpen };
    // Without the 3D stage a replay draws nothing, so it has nothing to explain.
    this.legend.hidden = (this.state.lens === "experiments" && !chrome.legend) || chrome.legend === false; // false: a view with nothing to explain (a model system's card)
    if (this.legend.hidden) return;
    const atlas = this.model.raw.proteins;
    if (chrome.legend || (this.state.lens === "proteins" && atlas)) {
      // The protein atlas: how sure each mapping is, in the inventory's own words.
      const legend = chrome.legend || { title: "Mapping", items: atlas.mappings.map((item) => ({ ...item, swatch: `map-${item.id}` })) };
      // A species' findings add a block. On all but a tall window the evidence block then starts closed, so the card keeps its room.
      const filter = chrome.findings && chrome.filter && this.clientHeight < 1040 ? { ...chrome.filter, folded: true } : chrome.filter;
      // A view may ask for its marks to fold away (a replay whose layers add signs of their own).
      // On a phone the atlas's caveat is the legend's opening words (renderChrome hides it from over the picture).
      const full = this.withEntries(chrome);
      const lead = this.caveatInLegend(full) ? full.caveat : null;
      this.legend.render({ ...base, ...legend, filter, findings: chrome.findings, folded: legend.folded || this.clientHeight < 880, ...(lead ? { lead } : {}) });
      return;
    }
    const counts = new Map();
    for (const entity of this.shownEntities()) if (entity.status) counts.set(entity.status, (counts.get(entity.status) || 0) + 1);
    const items = this.model.raw.statuses.map((status) => ({ id: status.id, label: status.label, description: status.description, count: counts.get(status.id) || 0, swatch: status.id }));
    // Which parts run together in one model today: the answer to "is this one whole cell yet?"
    const filter = chrome.together?.length ? { title: "Runs together in", items: chrome.together, active: chrome.togetherActive } : null;
    let note = null;
    if (this.state.lens === "cell") {
      const text =
        chrome.view?.colour === "status"
          ? "Colour and form show status. Clear glass shapes and grey lines are scenery."
          : "Colour shows the kind of part, and every part is drawn whole. The dot beside each name is its status; Colour: Status shows what is not built as grey sketches. Clear glass shapes and grey outlines are scenery.";
      note = { swatch: "illustration", text };
    }
    // Whose reading these statuses are, and where the engine's own record of standing is (the overlay's `status_reading`):
    // the legend's opening words, wherever it lists the map's statuses.
    // On a phone held sideways the view's caveat stands there, before them.
    const full = this.withEntries(chrome), lead = [this.caveatInLegend(full) ? full.caveat : null, this.model.raw.status_reading].filter(Boolean).join(" ");
    if (lead) base.lead = lead;
    // On a phone with a panel open the legend has little room above the panel: the Flux switch stands first there.
    this.legend.render({ ...base, title: "Status", items, filter, note, layers: chrome.flux || null, layersFirst: isPhone(this.offsetWidth) && Boolean(this.state.selected) });
  }

  renderIndex() {
    if (!this.state.indexOpen) return;
    const sections = this.sections();
    for (const section of sections) this.awaitPending(section, this.model);
    this.index.render({ sections, selected: this.state.selected });
  }

  /**
   * A part whose card, or a list whose section, waits on a file the page reads when it is first asked for (`pending`: the
   * Laws library's Lean claims, src/lenses/laws_claims.js): once the file is read the panel and the list are drawn again,
   * with whatever is chosen then, so that a choice made meanwhile is never left waiting.
   */
  awaitPending(entity, model) {
    const pending = entity?.pending;
    if (pending && !(this.pendingSeen ??= new WeakSet()).has(pending)) {
      this.pendingSeen.add(pending);
      pending.then(() => {
        if (this.model !== model) return;
        if (!this.state.about) this.renderPanel();
        this.renderIndex();
      });
    }
    return entity;
  }

  renderPanel() {
    // About stands in the panel's place over the part chosen (src/ui/about.js): closed, that part's panel is back.
    const open = Boolean(this.state.selected) || Boolean(this.state.about);
    const { lens, selected, species, about } = this.state;
    const model = this.model;
    const evidence = !about && (lens === "proteins" || lens === "machines")
      ? model?.requestUnitEvidence(selected, species, (file) => loadBeside(file, { root: this.ownerDocument }))
      : null;
    if (this.panelEvidence !== evidence) {
      this.panelEvidence = evidence;
      if (evidence?.status === "loading") evidence.ready.then(() => {
        if (this.model === model && this.panelEvidence === evidence) this.renderPanel();
      });
    }
    if (about) this.panel.showOwn(this.about.panel());
    else this.panel.show({ model, entity: this.awaitPending(this.lookup(selected), model), evidence, retry: () => {
      model.unitEvidence.delete(species);
      this.renderPanel();
    } });
    for (const button of this.shadowRoot.querySelectorAll(".species-state")) button.setAttribute("aria-pressed", String(/^(species|model):[^:]+$/.test(this.state.selected || ""))); // a species' panel, or a model system's own
    const had = this.frame.classList.contains("has-panel");
    this.frame.classList.toggle("has-panel", open);
    if (!open) this.toggleViewCard(false); // the card folds again with the next panel
    if (had !== open && isPhone(this.offsetWidth)) this.renderLegend(); // the Flux switch moves to the legend's head, or back
    if (this.graphicsPlace() !== this.graphicsAt) this.renderLook(); // beside a panel the choice of a quality level folds
    else this.placePace();
    this.placeSheet();
    this.placeFoot();
    if (this.state.lens === "proteins" && this.current?.mounted) renderAtlasNav(this, this.current.chrome().nav || null); // the trail names what is chosen
    if (this.stage) {
      const edges = this.readEdges();
      const narrow = isPhone(this.offsetWidth);
      const side = this.sidePanel();
      // On a phone the picture is centred in the band left free: from what stands under the bar (the folded card's button)
      // down to the first of what stands on the sheet's top edge (a replay's timeline, the legend's title, the look's
      // switch) or the sheet itself, so that the chosen part and its name are under none of them.
      let bottom = 0;
      if (narrow && open) {
        const origin = this.getBoundingClientRect().top, shown = (element) => element && !element.hidden && element.getClientRects().length > 0;
        const top = Math.max(0, ...[this.bar, this.viewToggle].filter(shown).map((element) => element.getBoundingClientRect().bottom - origin));
        const look = this.lookBox.hidden ? null : this.lookBox.querySelector(".look-switch");
        const floors = [side ? null : this.panel, this.timeline, look].filter(shown).map((element) => element.getBoundingClientRect().top - origin);
        if (shown(this.legend)) floors.push(this.legend.getBoundingClientRect().bottom - origin - Math.min(this.legend.offsetHeight, 56)); // its title, open or not
        const foot = this.offsetHeight;
        bottom = Math.max(0, foot - top - Math.min(foot, ...floors));
      }
      // A replay's sweeps' card at the right of a wide window: the picture has the room between it and the cards on the left (the replay frames its sheet there).
      const sweep = !narrow && !open && !this.sweepCard.hidden && this.sweepCard.getClientRects().length ? this.getBoundingClientRect().right - this.sweepCard.getBoundingClientRect().left + 12 : 0;
      // A view that asks for its room clear of the cards on the left (the Laws library) has it on a wide window.
      const left = !narrow && (this.current?.wantsLeftRoom || sweep) ? Math.max(0, ...[this.viewCard, this.legend].filter((element) => element && !element.hidden && element.getClientRects().length).map((element) => element.getBoundingClientRect().right - this.getBoundingClientRect().left + 12)) : 0;
      this.stage.setInsets({ ...(open ? (side ? { bottom, right: this.panel.offsetWidth + Math.max(12, edges.right) } : narrow ? { bottom } : { right: this.panel.offsetWidth + Math.max(16, edges.right) }) : sweep ? { right: sweep } : {}), ...(left ? { left } : {}) });
      // Where the cards on the left end, on a wide window, whether or not the view takes its room clear of them: what a
      // view's words over the picture keep clear of (spatial.js, fitNotes; the picture itself is not moved for them).
      this.stage.cardsLeft = narrow ? 0 : Math.max(edges.left, ...[this.viewCard, this.legend].filter((element) => element && !element.hidden && element.getClientRects().length).map((element) => element.getBoundingClientRect().right - this.getBoundingClientRect().left + 12));
      // The names keep out from under the bar, and from under the row of buttons below it where a panel folds the cards on the left.
      this.labels.keepClear.top = open && globalThis.matchMedia?.(TIGHT).matches ? 112 : 56;
      this.current?.roomChanged?.();
    }
  }

  /** What the phone itself covers of the window's edges, in pixels (styles.js, --edges): nothing on most windows. The views' sums read it from the stage. */
  readEdges() {
    const [left = 0, right = 0, bottom = 0] = getComputedStyle(this.frame).getPropertyValue("--edges").trim().split(/\s+/).map((length) => Number.parseFloat(length) || 0);
    this.frame.classList.toggle("is-edged", left + right > 32);
    return (this.stage.edges = { left, right, bottom });
  }

  // ------------------------------------------------------------ pointer and keys

  listen() {
    const canvas = this.canvas;
    let pending = null;
    canvas.addEventListener("pointermove", (event) => {
      if (event.buttons || event.pointerType === "touch") return;
      pending = { x: event.clientX, y: event.clientY };
      pending.at = { x: event.offsetX, y: event.offsetY };
      requestAnimationFrame(() => {
        if (!pending || canvas !== this.canvas || !this.stage || !this.current) return;
        const drawn = this.stage.pick(pending.x, pending.y, this.current.pickRoots), hit = this.current.meets ? this.current.meets(drawn, pending.at) : drawn; // a view may have more there than the picture gives
        nameProtein(this, hit, pending.at); // a protein of the cell's own, where the picture is filled with them
        pending = null;
        this.current.setHover(hit?.id || null);
        canvas.style.cursor = hit ? "pointer" : "grab";
      });
    });
    canvas.addEventListener("pointerleave", () => this.current?.setHover(null));
    // A press anywhere but on it closes the folded choice of a quality level.
    this.shadowRoot.addEventListener("pointerdown", (event) => event.composedPath().includes(this.graphicsPick) || this.toggleGraphics(false), { signal: this.connection.signal });
    canvas.addEventListener("pointerdown", () => this.hint.classList.add("is-off"), { once: true });
    canvas.addEventListener("wheel", () => this.hint.classList.add("is-off"), { once: true, passive: true });
    canvas.addEventListener("pointerup", (event) => {
      const label = this.pressedLabel;
      this.pressedLabel = null;
      if (this.stage.rig.dragged || event.button > 0 || label === "") return;
      if (label) {
        if (!this.current.openOnMap?.(label)) this.select(label, { pressed: true });
        return;
      }
      const hit = this.stage.pick(event.clientX, event.clientY, this.current.pickRoots);
      const met = this.current.meets ? this.current.meets(hit, { x: event.offsetX, y: event.offsetY }, event.pointerType === "touch") : hit; // a view may have more there than the picture gives
      if (this.current.openOnMap?.(met?.id)) return;
      if (event.pointerType === "touch" && nameProtein(this, met, { x: event.offsetX, y: event.offsetY }, true)) return;
      this.current.picked?.(met); // where it was pressed: a foot that has a machine is looked at closer there
      this.select(met?.id || null, { pressed: true });
    });
    // Labels lie over the canvas. A press on one is handed to the camera control, which
    // captures the pointer on the canvas: a drag turns the view, a plain click selects the label.
    const labels = this.labelBox;
    labels.addEventListener("pointerdown", (event) => {
      // Words that stand for no part turn the view too (on a small phone with a panel open they cover all the picture left), and a plain
      // press on them chooses nothing (""); what is pressed in its own right, a link or a button among them, keeps its press.
      const button = event.target.closest("[data-label]");
      if (event.button > 0 || (!button && event.target.closest("a, button, input, select, summary, svg, [role], [tabindex]"))) return;
      this.pressedLabel = button ? button.dataset.label : "";
      this.hint.classList.add("is-off");
      this.stage.rig.down(event);
      event.preventDefault();
    });
    labels.addEventListener("wheel", (event) => this.stage.rig.wheel(event), { passive: false });
    labels.addEventListener("pointerover", (event) => {
      const button = event.target.closest("[data-label]");
      if (button && !event.buttons) this.current?.setHover(button.dataset.label);
    });
    labels.addEventListener("pointerout", (event) => {
      if (event.target.closest("[data-label]") && !event.buttons) this.current?.setHover(null);
    });
    canvas.addEventListener("keydown", (event) => {
      // A view that steps through its parts (the Laws library): ] or Page Down to the next, [ or Page Up to the one before.
      const step = { "]": 1, PageDown: 1, "[": -1, PageUp: -1 }[event.key];
      if (step && this.current?.step) {
        this.select(this.current.step(step), { fly: true });
        event.preventDefault();
      } else if (this.stage.rig.nudge(event.key)) event.preventDefault();
      else if (event.key === " " && this.current?.player?.run) {
        // In a replay, the space bar plays and pauses.
        this.current.player.toggle();
        event.preventDefault();
      }
    });
    this.shadowRoot.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        if (!this.graphicsList.hidden) {
          this.toggleGraphics(false);
          this.graphicsToggle.focus({ preventScroll: true });
        } else if (this.state.railOpen) {
          // The folded rail of a phone closes first, and the focus goes back to its button; so does a view's card opened over a panel.
          this.toggleRail(false);
          this.railToggle.focus({ preventScroll: true });
        } else if (this.state.viewOpen && this.state.selected) {
          this.toggleViewCard(false);
          this.viewToggle.focus({ preventScroll: true });
        } else if (this.state.about) this.about.toggle(false); // About closes first, and the focus goes back to what opened it
        else if (this.current?.escape?.()) return; // the protein atlas's own proteins: one level of its trail back
        else if (this.state.selected) this.select(null);
        else if (this.current?.back?.()) return;
        else if (this.state.indexOpen) this.toggleIndex(false);
      }
    }, { signal: this.connection.signal });
  }
}

customElements.define("cells-viewer", CellsViewer);
