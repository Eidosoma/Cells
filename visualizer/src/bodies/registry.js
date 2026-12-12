// The body models there are (src/bodies/body_model.js): one table. A new model is its class and one entry here.
//
// A model is a kind of body, and names no species. Which species it can draw comes from the scene: every species
// whose entry holds what the model's `preset` asks for is a choice of its own, named "<model>.<species>". That id is
// what the page's address carries (`body=`). A package names a model by the contract's kind (body_model@1:
// `rod_bacterium`), which a class gives as its `kind`, and may name an organism by its taxon (an NCBI Taxonomy id),
// which a species' entry carries as `taxon` (docs/spatial_replay_v2/BODY_MODELS.md).

import { RodBacterium } from "./rod_bacterium.js";

/** Every model, by its id. */
export const BODY_MODELS = Object.freeze({ [RodBacterium.id]: RodBacterium });

/** The model that draws a kind the contract names (body_model@1), or null where this viewer has none. */
export const modelOfKind = (kind) => Object.values(BODY_MODELS).find((model) => model.kind === kind) ?? null;

/**
 * The models a scene's species give, in the table's order and then the scene's:
 * [{ id, model, params, label, taxon }], `model` the class, `params` what its preset read from the species' entry,
 * `label` what the page calls the choice, and `taxon` the species' own (null where its entry gives none).
 */
export function bodyChoices(species = []) {
  const found = [];
  for (const model of Object.values(BODY_MODELS)) {
    for (const entry of species ?? []) {
      const params = model.preset(entry);
      if (params) found.push({ id: `${model.id}.${entry.id}`, model, params, label: `${entry.label}, a ${model.label}`, taxon: Number.isInteger(entry.taxon) ? entry.taxon : null });
    }
  }
  return found;
}

/** The choice an id names among a scene's species, or null. */
export const bodyChoice = (id, species = []) => bodyChoices(species).find((choice) => choice.id === id) ?? null;
