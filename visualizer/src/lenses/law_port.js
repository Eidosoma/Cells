// What a unit of the Protein atlas says of a law no active model declares, from the law-port
// inventory (data/laws/law_port.json, cells.visualizer.law_port@1, schema/LAWS_LIBRARY.md).
//
// On 17 November 2026 the project decided to port tested older laws to the active engine
// (D211), and the law-port inventory gave each law behind the atlas's units a mark. The page's
// words for each mark are here and nowhere else. They are the lead's words, given to the
// viewer on 17 November 2026, and stand letter for letter: "tested" is the inventory's word for
// a passing test of the old kernel, not a judgement of the engine, and "declared" is not a level.
// On 16 December 2026 the words for "port as is" were brought level with D386 and D454, in the
// engine lead's suggested wording: the kernels are kept in the engine's live laws for later
// porting, and no port is scheduled. Three laws that the inventory marks have moved on since
// (D386): they have words of their own (MOVED_SINCE).
//
// A law the inventory has no row for keeps the words the unit's panel gave it before (in
// laws_card.js): no mark is guessed.

export const LAW_PORT_FORMAT = "cells.visualizer.law_port@1";

/**
 * Each mark's words, in the order a unit's panel says them. A law that is not a port has words
 * of its own, keyed by the law as the inventory names it; a row the source has no words for gets
 * none, and keeps the panel's earlier words.
 */
export const PORT_PHRASES = {
  "port as is": "Listed in Cells' law inventory, implemented in older code and tested; not yet declared by an active model. Retained in the engine's live laws for later porting (D211, D386); unscheduled under D454.",
  "fold into an owner's planned law": "Listed in the law inventory; to be rebuilt as the cardiac lane's laws (D211).",
  "not a port": {
    "mitochondrial_passive_continuous_si@1": "Covered by the mitochondria design (D193)",
    "junction_flux() of emt_mirna_pair@1 (no ID)": "A feature request (FR-16)",
  },
};

/**
 * Laws the inventory of 17 November 2026 marks, which the engine has moved on from since (D386, with the
 * cleanup of older code that landed on 26 November 2026, D390): their own words, in place of their mark's.
 * Two were built again under new names, which the Laws library shows, though not as the same IDs (so the unit's
 * panel names them in words, and opens no door); the third's source left the engine.
 */
export const MOVED_SINCE = {
  "nkcc_reversible_tanh@1": "Listed in the law inventory and tested in older code; built again on 25 November 2026 under a new name, cells.cycle.na_k_2anion_symport_reversible_tanh@1, which the Laws library shows: a manufactured rate form (D386).",
  "ncx_3na_1ca_symmetric_barrier@1": "Listed in the law inventory and tested in older code; built again on 25 November 2026 under a new name, cells.cycle.sodium_calcium_exchange_symmetric_barrier@1, which the Laws library shows: a synthetic form of three sodium for one calcium, not the cardiac lane's exchanger, which stays designed (D386, D387).",
  "cell_zone_transporter@1": "Listed in the law inventory and tested in older code; its source left the engine with the older code, and it is not to be ported: it is BETSE's transporter network, which the engine's own code does not hold (D386).",
};

/** A law ID as the atlas writes it: a name and a version, with no space. */
const LAW_ID = /^[A-Za-z_][A-Za-z0-9_.]*@[0-9]+$/;
const firstWord = (text) => String(text).trim().split(/\s+/)[0];

/** The words for one row of the table, or null where the source has none. */
export function phraseOf(row) {
  if (typeof MOVED_SINCE[row?.law] === "string") return MOVED_SINCE[row.law];
  const said = PORT_PHRASES[row?.mark];
  if (typeof said === "string") return said;
  return said && typeof said === "object" && typeof said[row.law] === "string" ? said[row.law] : null;
}

/** The table, where the scene carries one of this format; null otherwise. */
export function portTable(scene) {
  const table = scene?.law_port;
  return table?.format === LAW_PORT_FORMAT && Array.isArray(table.rows) ? table : null;
}

/**
 * The row of the table for one law a unit's panel names, or null.
 * - A row with a law ID is the law of that ID, as written, on a unit the row names.
 * - A row without one (the inventory's words for a function in a model's profile) is, on a unit
 *   it names, that unit's one law that is not an ID and begins with the same word (the function's
 *   name): never a law of another unit, and nothing where a unit has two such laws.
 */
export function rowFor(table, unit, law, laws = [law]) {
  if (!table || !unit) return null;
  for (const row of table.rows) {
    if (!row.units?.includes(unit)) continue;
    if (row.has_id && row.law === law) return row;
    if (!row.has_id && !LAW_ID.test(law)) {
      const words = laws.filter((item) => !LAW_ID.test(item) && firstWord(item) === firstWord(row.law));
      if (words.length === 1 && words[0] === law) return row;
    }
  }
  return null;
}

/**
 * The lines a unit's panel gives its laws that no active model declares: one for each mark's
 * words, the laws of the same words gathered and named as the panel names them, in the marks'
 * order; and the laws the table has no row (or the source no words) for, to be said as before.
 * `unit`: the unit's code (U05); `undeclared`: its laws no active model declares; `laws`: all it names.
 */
export function portLines(table, unit, undeclared, laws = undeclared) {
  const groups = new Map(), uncovered = [];
  for (const law of undeclared) {
    const row = rowFor(table, unit, law, laws);
    const phrase = row ? phraseOf(row) : null;
    if (!phrase) {
      uncovered.push(law);
      continue;
    }
    if (!groups.has(phrase)) groups.set(phrase, { mark: row.mark, phrase, laws: [] });
    groups.get(phrase).laws.push(law);
  }
  const order = Object.keys(PORT_PHRASES);
  const lines = [...groups.values()]
    .sort((a, b) => order.indexOf(a.mark) - order.indexOf(b.mark))
    .map((group) => ({ ...group, label: `${group.laws.join(", ")}: ${group.phrase}` }));
  return { lines, uncovered };
}
