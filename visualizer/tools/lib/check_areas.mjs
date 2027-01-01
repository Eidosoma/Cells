// What a change can break in the browser check (tools/check_all.mjs), for the selection by change (tools/check_select.mjs).
// The page is one bundle of src/main.js, so what it imports cannot narrow a change to the scenarios it touches: a change is
// mapped instead by the view it belongs to and the data that view reads. Each rule names files (globs over paths from this
// folder: `*` within one folder, `**` across folders) and the scenarios that open what they draw (regular expressions over
// the scenarios' names). Three more kinds of rule stand beside the areas:
//   - WIDE: files every view goes through (the page, its stage, its panel and legend, the servers and the browser's helpers);
//     a change there runs the routine set, every scenario but those kept for a release;
//   - a check tool's own files, found by reading them (tools/check_select.mjs): the tool, what it imports under tools/ and
//     the files it names; a change there runs the tool's scenarios;
//   - NO_BROWSER: files no scenario opens, each with why (their outputs are data the areas name, or they run outside the page).
// A file under src/ or tools/ that no rule names is unknown, and runs the routine set: tests/check_select.test.mjs holds that
// none is unknown today, so that a new file is given its rule when it lands.
//
// Built on 13 December 2026 from the test-time audit's map (each scenario read for the views it opens and the data it reads),
// with the spatial parts' map of what each part's rows assert on. An area marked `otherwise` is taken for a file only where
// no other area names it.

/** Files every view goes through: a change runs the routine set. */
export const WIDE = [
  "src/main.js", "src/page.html", "src/page.css", "src/three.js",
  "src/ui/viewer.js", "src/ui/styles.js", "src/ui/panel.js", "src/ui/legend.js", "src/ui/dom.js", "src/ui/index.js",
  "src/ui/atlas_nav.js", "src/ui/about.js",
  "src/core/**",
  "src/scene/model.js", "src/replay/format.js", "src/replay/run.js",
  "tools/serve.mjs", "tools/check_all.mjs", "tools/chrome_gpu.sh",
  "tools/lib/build_page.mjs", "tools/lib/browser_lock.mjs", "tools/lib/browser_page.mjs", "tools/lib/page_waits.mjs", "tools/lib/measures.mjs",
  "data/architecture/**", "data/site/about.json",
  "package.json", "package-lock.json", "vendor/**",
];

const SPATIAL = "^spatial-";

/** The views: the files each draws from, and the scenarios that open it. */
export const AREAS = [
  {
    area: "the Machines tab",
    files: ["src/lenses/machines.js", "src/lenses/machines_card.js", "src/lenses/machines_data.js", "src/lenses/machines_layout.js", "src/lenses/machines_levels.js", "src/lenses/machines_styles.js",
      "src/lenses/machine_parts.js", "src/lenses/machine_shape.js", "src/lenses/outline_parts.js", "src/lenses/shapes.js",
      "data/catalogue/**", "data/machines/**", "data/measures/**"],
    scenarios: ["^catalogue-", "^stages-", "^machine-(main|phone)$", "^look-quality$", "^fetches$"],
  },
  { area: "the Machines tab's shelf of organelles", files: ["src/lenses/machines_shelf.js"], scenarios: ["^catalogue-shelf"] },
  {
    area: "the Protein atlas",
    files: ["src/lenses/proteins.js", "src/lenses/protein_shelves.js", "src/lenses/shelves_view.js", "src/lenses/protein_parts.js",
      "src/lenses/protein_bodies.js", "src/lenses/protein_stage.js", "src/lenses/protein_units.js", "src/lenses/proteins_levels.js", "data/proteins/**", "data/evidence/**"],
    scenarios: ["^shelves-", "^input-(atlas|species|units)$", "^species$", "^laws-address$", "^catalogue-(main|human|benches)", "^machine-(main|phone)$", "^look-views$", "^fetches$"],
  },
  {
    area: "the Cell view, its flux and its look",
    files: ["src/lenses/cell.js", "src/lenses/cell_*.js", "src/lenses/sheet_*.js", "src/lenses/body_*.js", "tools/lib/body_files.mjs", "tools/lib/thin_mesh.mjs", "tools/lib/heart_*.mjs", "src/lenses/parts/**", "src/layers/cellflux.js", "src/layers/flux.js", "src/layers/loop.js",
      "src/layers/closeup.js", "src/layers/statement.js", "src/layers/scale.js", "src/lenses/protein_words.js", "src/ui/protein_key.js", "data/species/**", "data/parts/**", "data/layers/flux.json"],
    scenarios: ["^flux-", "^input-(cell|zoom|species)$", "^cell-", "^look-", "^stages-", "^machine-", "^fetches$", "^laws-(address|main)$", "^origin-(main|dark|short)$", "^species"],
  },
  {
    area: "a machine's closer view",
    files: ["src/lenses/machine_view.js", "src/layers/machine_motion.js", "src/lenses/cell_structures.js"],
    scenarios: ["^machine-", "^catalogue-address$", "^cell-ecoli$"],
  },
  { area: "the life stages", files: ["src/scene/life_stages.js", "src/ui/timeline.js", "src/lenses/life_*.js", "tools/lib/life_*.mjs"], scenarios: ["^stages-"] },
  {
    area: "the species switch and the model systems",
    files: ["src/scene/entries.js", "src/ui/entry_views.js", "src/ui/model_views.js", "src/lenses/entry_card.js", "src/lenses/haloferax.js", "src/lenses/physarum.js",
      "src/lenses/vesicle*.js", "data/models/**"],
    scenarios: ["^species", "^input-species$", "^catalogue-tabs$", "^origin-vesicles"],
  },
  {
    area: "the origin of life",
    files: ["src/lenses/lineage*.js", "src/lenses/lipid_*.js", "src/lenses/assembly_*.js", "src/lenses/protocell_marks.js", "src/lenses/similarity_marks.js",
      "src/lenses/composition_marks.js", "src/lenses/catalysis_table.js", "src/ui/origin_styles.js", "data/origin/**"],
    scenarios: ["^origin-", "^junctions-levin", "^landing-", "^look-loss$", "^catalogue-tabs$"],
  },
  {
    area: "the Laws library",
    files: ["src/lenses/laws*.js", "src/lenses/law_port.js", "data/laws/**"],
    // catalogue-main: the Machines panels' lines on laws read each law's standing from this library's list.
    scenarios: ["^laws-", "^origin-address$", "^landing-", "^look-loss$", "^catalogue-tabs$", "^catalogue-main$"],
  },
  { area: "the Engine view", files: ["src/lenses/stack.js", "src/lenses/map_standing.js", "data/engine/**"], scenarios: ["^input-(engine|atlas)$", "^laws-(main|gone)$", "^landing-"] },
  {
    area: "the Experiments tab's landing",
    files: ["src/ui/landing.js", "src/replay/landing.js", "src/replay/catalogue.js", "data/replays/**", "data/site/packages.json"],
    scenarios: ["^landing-", "^input-experiments$", "^tissue-", "^junctions-levin", "^fetches$", "^spatial-pages$"],
  },
  {
    area: "the Experiments tab's replays, layers, junctions and sweeps",
    files: ["src/lenses/replay.js", "src/layers/**", "src/replay/source.js", "src/replay/player.js", "src/replay/sweep.js", "src/replay/ramp.js",
      "src/replay/trace.js", "src/replay/trace_reading.js", "src/ui/experiment_paper.js", "data/layers/**", "tools/references/secreted-species-dev-run-*.json"],
    scenarios: ["^layers-", "^junctions-", "^input-experiments$", "^fetches$", "^flux-loop$", "^tissue-", "^origin-engine"],
  },
  {
    area: "the tumour tissue",
    files: ["src/ui/tissue_part.js", "src/ui/tissue_styles.js", "src/lenses/tissue_line.js", "src/replay/tissue_line.js", "src/replay/tissue_play.js"],
    scenarios: ["^tissue-", "^junctions-levin", "^landing-", "^fetches$"],
  },
  { area: "the exported page and what it fetches", files: ["tools/export_page.mjs", "tools/lib/fetch_budget.mjs", "tools/references/fetches.json"], scenarios: ["^fetches$"] },
  // The spatial replay's view: a file whose rows the spatial auditor found in only some parts runs those parts and the
  // pages part (the landing's list, a package opened and played); any other spatial file runs every part.
  {
    area: "the spatial replay's charts",
    files: ["src/lenses/spatial_workbench*.js", "src/lenses/spatial_chart.js", "src/spatial/series.js", "src/charts/**", "tools/chart_replay.mjs"],
    scenarios: ["^spatial-(pages|charts|models|shapes|fields|modelled|hints)$"],
  },
  {
    area: "the spatial replay's bodies drawn by their models",
    files: ["src/lenses/spatial_body.js", "src/bodies/binding.js", "src/bodies/body_model.js", "src/bodies/rod_bacterium.js", "src/bodies/registry.js"],
    scenarios: ["^spatial-(pages|models|shapes|bodies|many|hints|modelled)$"],
  },
  {
    area: "the spatial replay's threads and the machine at a foot",
    files: ["src/bodies/thread_forms.js", "src/bodies/filament_forms.js", "src/bodies/foot_machine.js"],
    scenarios: ["^spatial-(pages|bodies|many|models|modelled)$", "^machine-"],
  },
  { area: "the spatial replay's paths", files: ["src/lenses/spatial_path.js"], scenarios: ["^spatial-(pages|models|fields|bodies|many)$"] },
  {
    area: "the spatial replay's surfaces and sheets",
    files: ["src/lenses/spatial_surface.js", "src/lenses/spatial_sheet.js", "src/lenses/spatial_junctions.js", "src/lenses/spatial_edges.js", "src/lenses/spatial_segment.js"],
    scenarios: ["^spatial-(pages|shapes|fields)$"],
  },
  { area: "the spatial replay's forms", files: ["src/lenses/spatial_forms.js", "src/lenses/spatial_swept.js", "src/lenses/spatial_finish.js"], scenarios: ["^spatial-(pages|models|shapes|bodies)$"] },
  {
    area: "the spatial replay's comparisons",
    files: ["src/lenses/spatial_compare.js", "src/spatial/comparisons.js", "src/spatial/lineup.js"],
    scenarios: ["^spatial-(pages|shapes|fields|hints|modelled)$"],
  },
  { area: "the spatial replay's colour by value", files: ["src/lenses/spatial_colour.js"], scenarios: ["^spatial-(pages|models|shapes|fields|grids|bodies)$"] },
  { area: "the spatial replay's fields", files: ["src/lenses/spatial_field.js", "src/spatial/fields.js"], scenarios: ["^spatial-(pages|fields|grids|modelled|bodies|hints|many)$"] },
  {
    area: "the spatial replay's fields on a grid",
    files: ["src/lenses/spatial_field_grid.js", "src/lenses/spatial_cloud.js", "src/lenses/spatial_eaten.js", "src/lenses/spatial_field_path.js", "src/spatial/grid_reader.js"],
    scenarios: ["^spatial-(pages|grids|hints|many)$"],
  },
  { area: "the spatial replay's populations", files: ["src/lenses/spatial_population.js"], scenarios: ["^spatial-(pages|fields|bodies|modelled|many)$"] },
  { area: "the spatial replay's trails", files: ["src/lenses/spatial_trails.js"], scenarios: ["^spatial-(pages|fields|modelled|bodies|hints|many)$"] },
  { area: "the spatial replay's exchanges", files: ["src/lenses/spatial_exchange.js", "src/spatial/exchange_reader.js"], scenarios: ["^spatial-(pages|modelled|bodies|hints|many)$"] },
  {
    area: "how a part is modelled",
    files: ["src/lenses/spatial_modelled.js", "src/spatial/modelled.js", "src/lenses/spatial_inspector.js"],
    scenarios: ["^spatial-(pages|modelled|bodies)$"],
  },
  { area: "the spatial replay's outlines", files: ["src/lenses/spatial_outline.js"], scenarios: ["^spatial-(pages|modelled|bodies|many)$"] },
  {
    area: "the spatial replay's hints and presets",
    files: ["src/lenses/spatial_hints.js", "src/lenses/spatial_presets.js", "src/spatial/presentation.js"],
    scenarios: ["^spatial-(pages|hints|many|bodies)$"],
  },
  // Every package open goes through the rest (its fetches, each run's whole check, the view, its card, legend and words):
  // a spatial file that no area above names runs every part.
  { area: "the spatial replay's view", files: ["src/lenses/spatial*.js", "src/spatial/**", "tests/engine-packages/**", "tools/references/spatial_rows.json"], scenarios: [SPATIAL], otherwise: true },
];

/** Files no scenario opens, each with why. */
export const NO_BROWSER = [
  { files: ["src/standalone/**", "tools/build_view_page.mjs"], why: "the standalone pages of a view, held by tests/standalone_page.test.mjs; the page the browser check opens does not load them" },
  { files: ["tools/build_*.py", "tools/build_bodies.mjs", "tools/gather_*.py", "tools/extract_*.py", "tools/import_protein_inventory.py", "tools/measure_particle.py", "tools/shape_particle.py", "tools/shape_units.py",
    "tools/read_planarian_scan.py", "tools/move_paths.py", "tools/lib/protein_atlas.py", "tools/lib/proteome_shelves.py", "tools/lib/species.py", "tools/lib/protein_copies.py", "tools/lib/entries.py",
    "tools/lib/ribosome.py", "tools/lib/hex_layout.py", "tools/lib/static_eval.py", "tools/lib/vesicle_bundle.py"],
  why: "a tool that writes tracked data: the page reads what it wrote (data/), and a change to the data runs that data's area" },
  { files: ["tools/adapt_run.py", "tools/adapt_assembly_run.py", "tools/lib/saved_runs.mjs", "tools/replay_schema.py", "tools/lib/replay_contract.py", "tools/lib/npy_reader.py", "tools/make_run_fixture.py",
    "tools/reference_flow.py", "tools/check_package.py", "tools/check_machine_sources.py", "tools/make_engine_view_fixture.sh"],
  why: "the adapter and its contract write the replays under out/runs, made before a check and never by it; their own tests hold them" },
  { files: ["tools/stage_publish.py", "tools/stage_site.mjs", "tools/make_site_packages.mjs", "tools/lib/site_packages.mjs", "tools/lib/site_passed.mjs", "tools/lib/traced_run.py", "tools/unlisted_experiment.mjs", "tools/make_share.mjs",
    "tools/make_stills.mjs", "tools/check_site.mjs", "tools/check_public.mjs", "tools/check_pictures.mjs", "tools/release*", "tools/lib/release_*.mjs", "deploy/**", "data/site/share.*"],
  why: "the site's staging and its own check (tools/check_site.mjs, run when a release is staged), with their Node tests" },
  { files: ["tools/screenshot.mjs", "tools/measure_charts.mjs", "tools/measure_spatial.mjs", "tools/make_synthetic_replay.mjs", "tools/make_assembly_example.mjs",
    "tools/make_chart_fixture.py", "tools/make_demo_*.py", "tools/check_names.mjs", "tools/lib/git_state.mjs", "tools/lib/colour_vision.mjs",
    "tools/lib/package_folder.mjs", "tools/check_select.mjs", "tools/lib/check_areas.mjs", "tools/lib/test_map.mjs"],
  why: "a tool run by hand or by the Node tests (a picture, a measure, a demonstration's package, the selection itself), never by a scenario" },
];

/** Paths outside src/ and tools/ that need no rule: what no scenario and no tool reads when it runs. */
export const NEVER_READ = ["docs/**", "README.md", ".gitignore", "schema/**", "tests/*.test.mjs", "artifacts.json"];

const compiled = new Map();
/** Whether `file` (a path from this folder) matches the glob `pattern`. */
export function matches(pattern, file) {
  let rx = compiled.get(pattern);
  if (!rx) {
    const body = pattern.split("**").map((piece) => piece.split("*").map((part) => part.replace(/[.+^${}()|[\]\\?]/g, "\\$&")).join("[^/]*")).join(".*");
    rx = new RegExp(`^${body}$`);
    compiled.set(pattern, rx);
  }
  return rx.test(file);
}
