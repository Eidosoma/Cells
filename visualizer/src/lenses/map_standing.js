// The engine's own standing beside a part of the Engine map, or a feature of Scope, that is exactly one piece or model of
// the engine: the overlay's `engine_id`, written by hand on that part alone and held by the strict extraction to an ID the
// declarations list (tools/extract_architecture.py, ties_not_declared). A part never gains a standing by sharing a name
// with a piece: only that field is read. The standing is shown apart from the map's own reading (the status chip), and no
// verdict is made of the two. Its words are the one resolver's (laws_standing.js), in the form of the Machines panels' lines
// on laws (machines_card.js: lawStanding, lawStandingLine, lawDoors); none is written here.

import { sourceLink, standingOf } from "./laws_standing.js";
import { lawDoors, lawLibrary, lawStanding, lawStandingLine } from "./machines_card.js";

export const BESIDE_TITLE = "How the engine's record states it";
export const BESIDE_NOTE = "The engine's own standing record for the one piece this part is, beside the map's reading above: the two are shown apart, and no verdict is made of them.";

/**
 * A tied part's standing: { section, doors }, the section first among the part's lists and the door to the piece's card in
 * the Laws library; null for a part with no tie. Where the page carries no Laws library, or its declarations do not list the
 * ID, the line says so (lawStandingLine) and no door is offered.
 */
export function standingBeside(entity, scene) {
  const id = typeof entity?.engine_id === "string" ? entity.engine_id : null;
  if (!id) return null;
  const said = lawStanding(id, scene);
  const library = lawLibrary(scene);
  const standing = library ? standingOf(id, library) : null;
  // The record's source as a link, where a level is stated: at the standing file's revision, as the Laws card links it.
  const source = standing?.stated ? standing.summary.source : null;
  const url = source ? sourceLink(scene?.meta, source.source, standing.summary.fromFile ? standing.file?.revision : standing.manifestRevision) : null;
  return {
    section: {
      title: BESIDE_TITLE,
      note: BESIDE_NOTE,
      items: [{ label: "The piece this part is", lines: [lawStandingLine(id, said)], links: url ? [{ text: source.short, url }] : [] }],
      count: false,
    },
    doors: lawDoors([{ laws: [id] }], scene),
  };
}
