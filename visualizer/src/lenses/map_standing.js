// The engine's own standing beside a part of the Engine map, or a feature of Scope, that is exactly one piece or model of
// the engine: the overlay's `engine_id`, written by hand on that part alone and held by the strict extraction to an ID the
// declarations list (tools/extract_architecture.py, ties_not_declared). A part never gains a standing by sharing a name
// with a piece: only that field is read. The standing is shown apart from the map's own reading (the status chip), and no
// verdict is made of the two. Its words are the one resolver's (laws_standing.js), in the form of the Machines panels' lines
// on laws (machines_card.js: lawStanding, lawStandingLine, lawDoors); none is written here. Whether the ID is a piece or a
// model is the resolver's to say too: the standing file holds models apart, under `models` (the first model tied, on 17
// December 2026, is the triangulated membrane model, D526).

import { pageId } from "./laws_data.js";
import { sourceLink, standingOf } from "./laws_standing.js";
import { lawDoors, lawLibrary, lawStanding, lawStandingLine } from "./machines_card.js";

export const BESIDE_TITLE = "How the engine's record states it";

/** The note under the title, for the one piece or the one model this part is. */
export const besideNote = (kind) => `The engine's own standing record for the one ${kind} this part is, beside the map's reading above: the two are shown apart, and no verdict is made of them.`;

/**
 * A tied part's standing: { section, doors }, the section first among the part's lists and the door to the piece's or the
 * model's card in the Laws library; null for a part with no tie. Where the page carries no Laws library, or its declarations
 * do not list the ID, the line says so (lawStandingLine), the ID is spoken of as a piece, and no door is offered.
 */
export function standingBeside(entity, scene) {
  const id = typeof entity?.engine_id === "string" ? entity.engine_id : null;
  if (!id) return null;
  const said = lawStanding(id, scene);
  const library = lawLibrary(scene);
  const standing = library ? standingOf(id, library) : null;
  const kind = standing?.kind === "model" ? "model" : "piece";
  // The record's source as a link, where a level is stated: at the standing file's revision, as the Laws card links it.
  const source = standing?.stated ? standing.summary.source : null;
  const url = source ? sourceLink(scene?.meta, source.source, standing.summary.fromFile ? standing.file?.revision : standing.manifestRevision) : null;
  return {
    section: {
      title: BESIDE_TITLE,
      note: besideNote(kind),
      items: [{ label: `The ${kind} this part is`, lines: [lawStandingLine(id, said)], links: url ? [{ text: source.short, url }] : [] }],
      count: false,
    },
    // A piece's door is the Machines panels' (lawDoors, which opens a declared piece only); a model's opens its card in the
    // Laws library by the same kind of address, which the library chooses as a press on the model would.
    doors: kind === "model" ? [{ label: `Explore ${standing.id} in the Laws atlas`, lens: "laws", value: pageId(standing.id) }] : lawDoors([{ laws: [id] }], scene),
  };
}
