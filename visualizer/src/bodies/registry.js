// The body models there are (src/bodies/body_model.js): one table. A new model is its class and one entry here.
//
// A model is a kind of body, and names no species. Which species it can draw comes from the scene: every species
// whose entry holds what the model's `preset` asks for is a choice of its own, named "<model>.<species>". That id is
// what the page's address carries (`body=`), and what a package would name at the contract's next revision
// (docs/spatial_replay_v2/BODY_MODELS.md).

import { RodBacterium } from "./rod_bacterium.js";

/** Every model, by its id. */
export const BODY_MODELS = Object.freeze({ [RodBacterium.id]: RodBacterium });

/**
 * The models a scene's species give, in the table's order and then the scene's:
 * [{ id, model, params, label }], `model` the class, `params` what its preset read from the species' entry, and
 * `label` what the page calls the choice.
 */
export function bodyChoices(species = []) {
  const found = [];
  for (const model of Object.values(BODY_MODELS)) {
    for (const entry of species ?? []) {
      const params = model.preset(entry);
      if (params) found.push({ id: `${model.id}.${entry.id}`, model, params, label: `${entry.label}, a ${model.label}` });
    }
  }
  return found;
}

/** The choice an id names among a scene's species, or null. */
export const bodyChoice = (id, species = []) => bodyChoices(species).find((choice) => choice.id === id) ?? null;
