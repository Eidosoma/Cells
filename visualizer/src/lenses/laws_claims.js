// The Lean proofs project's claims, as the Laws library shows them (schema/LAWS_LIBRARY.md, "The Lean
// project's claims"): read from the file the viewer's tool makes of the project's own index
// (data/laws/claims.json, tools/extract_lean_claims.py), fetched beside the page the first time a
// card of the library asks for it. Three questions are kept apart for each claim, in the index's own
// words: is it proved in Lean, did the tested engine reproduce it numerically, and what does biology
// say. How a piece of the engine stands is a fourth question, the engine's own: nothing here is ever
// a level of the engine, and nothing here is said beside a status.
//
// A claim is about the pieces its index entry names in formal.about, matched to a piece of the
// engine's declarations by its full ID as written, and to nothing else. Counted over pieces, a claim
// that names several counts once.
//
// What a numerical check found is the Lean project's recorded result (numerical.result), shown whole and
// as written, as its words: a piece that took part in a comparison is never said to have failed, and the
// viewer decides no fault of its own (finding 10 of the review of 20 December). Three revisions are said
// apart wherever the claims are: the engine shown here (the manifest's), the Lean inventory's
// (lean/registry.json's own), and each comparison's own tested and recorded revisions; beside them, the
// commit the viewer read lean/ at, which every link of a claim is pinned to.

import { loadBeside } from "./protein_shelves.js";

export const CLAIMS_FORMAT = "cells.visualizer.lean_claims@1";
/** Where the page finds the file: beside it (a page on disk carries it inside; the standalone Laws page in its scene). */
export const CLAIMS_FILE = "laws/claims.json";
/** The address of the list of every claim, and of one claim. */
export const LIST_ID = "laws:claims";
export const CLAIM_PREFIX = "laws:claim/";
export const claimPageId = (id) => CLAIM_PREFIX + id;
export const claimOf = (id) => (typeof id === "string" && id.startsWith(CLAIM_PREFIX) && id.length > CLAIM_PREFIX.length ? id.slice(CLAIM_PREFIX.length) : null);
export const isClaimsAddress = (id) => id === LIST_ID || Boolean(claimOf(id));

/** The library's words on a piece no claim names: "open" is kept for a claim that is itself open. */
export const NO_DIRECT = "No direct Lean claim listed";
export const LIST_TITLE = "Every claim of the Lean project's index";
export const PROOFS_TITLE = "Proofs in the Lean project";
/** The title of a claim's recorded result on its card: the Lean project's words, whole. */
export const RESULT_TITLE = "Its numerical result, in the Lean project's words";
/** The line a failed claim's entry says above its recorded result: the claim's check, never a piece's. */
export const FAILED_LINE = "The claim's numerical check failed. Its recorded result, in the Lean project's words:";
/** The swatch a claim and the list are listed with: a mark of the Laws library's own (laws_styles.js), never a status's. */
export const CLAIM_SWATCH = "laws-claim";

// Each status in the index's own words. A value these words do not know is said as written: none falls back to another.
const FORMAL = { proved: "proved", open: "open" };
const NUMERICAL = { checked: "checked", failed: "failed", open: "open" };
const BIOLOGY = { open: "open", not_assessable: "not assessable", supported: "supported", disagrees: "disagrees", mixed: "mixed" };
const ORDER = { formal: ["proved", "open"], numerical: ["checked", "failed", "open"], biology: ["open", "mixed", "not_assessable", "supported", "disagrees"] };
const said = (table, value) => (Object.hasOwn(table, value) ? table[value] : String(value).replace(/_/g, " "));
export const formalWords = (value) => said(FORMAL, value);
export const numericalWords = (value) => said(NUMERICAL, value);
export const biologyWords = (value) => said(BIOLOGY, value);

/**
 * A claim's biology in a few words: its status as written, and, where it is open and the index records evidence for it,
 * how much: open is never said alone as if nothing were known, and never as support.
 */
export function biologyLine(biology) {
  const evidence = (biology?.evidence || []).length;
  const words = biologyWords(biology?.status);
  return biology?.status === "open" && evidence ? `${words}; ${evidence} ${evidence === 1 ? "piece" : "pieces"} of evidence recorded` : words;
}

/** One claim's three answers on one line, each in the same words and weight. */
export const answersLine = (claim) => `Lean proof: ${formalWords(claim.formal)} · Numerical check: ${numericalWords(claim.numerical)} · Biology: ${biologyLine(claim.biology)}`;

const short = (revision) => (typeof revision === "string" ? revision.slice(0, 8) : null);
/** The engine revisions a claim's comparisons were tested at, each once, in the index's order. */
export const testedAt = (claim) => [...new Set((claim.comparisons || []).map((comparison) => comparison.engine_revision).filter((revision) => typeof revision === "string"))];

/**
 * Where a claim was tested, beside the engine shown here: each comparison apart, by its ID, with the engine revision it was
 * tested at and the revision that records its result (never two merged into one), each revision named for what it is, and
 * no word on whether a result still holds at another.
 */
export function testedLine(claim, manifest) {
  const at = testedAt(claim);
  const same = at.length > 0 && (claim.comparisons || []).every((comparison) => comparison.engine_revision === manifest?.revision);
  return `Tested, each comparison apart: ${ranWords(claim)}; the engine shown here is main ${manifest?.short || short(manifest?.revision)}${same ? ", the revision each was tested at" : ""}`;
}

/**
 * A failed claim's comparisons that ran several pieces, where the index records no result for it: then nothing says which piece
 * gave which value, and the card says so. Where a result is recorded its words say it, and this is empty.
 */
export function severalRan(claim) {
  return claim.numerical === "failed" && !hasResult(claim) ? (claim.comparisons || []).filter((comparison) => (comparison.pieces || []).length > 1) : [];
}
/** Whether the index records a numerical result for a claim, in words. */
export const hasResult = (claim) => typeof claim?.result === "string" && claim.result.length > 0;

/**
 * Each comparison's own revisions, one comparison at a time by its ID, in the index's order, never two merged into one: the
 * engine it was tested at (or that it ran against a reference) and the revision that records its result.
 */
const pairWords = (comparison) => `${comparison.id}: ${isRevision(comparison.engine_revision) ? `engine ${comparison.engine_revision.slice(0, 8)}` : "a reference"}, ${isRevision(comparison.record_revision) ? `recorded at ${comparison.record_revision.slice(0, 8)}` : "no record revision recorded"}`;
export const ranWords = (claim) => ((claim.comparisons || []).length ? claim.comparisons.map(pairWords).join("; ") : "no comparison recorded");
export const severalWords = (ran) => `${ran.length === 1 ? "Its comparison" : `${ran.length} of its comparisons`} ran ${ran.length === 1 ? `${ran[0].pieces.length} pieces` : "several pieces each"}, and ${ran.length === 1 ? "does" : "do"} not say which of them failed`;

/** Counts of a list of claims by one of their statuses, each claim once by its ID. */
export function tally(claims, key) {
  const seen = new Set(), counts = new Map();
  for (const claim of claims) {
    if (seen.has(claim.id)) continue;
    seen.add(claim.id);
    const value = key === "biology" ? claim.biology?.status : claim[key];
    counts.set(value, (counts.get(value) || 0) + 1);
  }
  return counts;
}

/** A tally in words, the index's order first, only the statuses that have a claim: a count of none is never said. */
export function tallyWords(counts, key) {
  const words = key === "formal" ? formalWords : key === "numerical" ? numericalWords : biologyWords;
  const order = [...ORDER[key], ...[...counts.keys()].filter((value) => !ORDER[key].includes(value)).sort()];
  return order.filter((value) => counts.get(value) > 0).map((value) => `${counts.get(value).toLocaleString("en-US")} ${words(value)}`).join(", ");
}

const isRevision = (value) => typeof value === "string" && /^[0-9a-f]{40}$/.test(value);

/** The structural rules of the file, as a list of problems (empty when it holds). The tests and the view share them. */
export function problemsOf(raw) {
  if (!raw || raw.format !== CLAIMS_FORMAT) return [`not a ${CLAIMS_FORMAT} file`];
  const problems = [];
  const index = raw.stamp?.index;
  if (!isRevision(index?.revision)) problems.push("the index's revision is not a full Git revision");
  if (index?.dirty !== false) problems.push("read from a lean/ with changes not committed");
  const claims = Array.isArray(raw.claims) ? raw.claims : [];
  if (!claims.length) problems.push("it holds no claim");
  const ids = new Set();
  const named = new Map();
  for (const claim of claims) {
    if (ids.has(claim.id)) problems.push(`${claim.id} is listed twice`);
    ids.add(claim.id);
    // Its recorded result: the index's words, or null where it records none; a member never left out.
    if (!Object.hasOwn(claim, "result")) problems.push(`${claim.id}: no recorded result member`);
    else if (claim.result !== null && !hasResult(claim)) problems.push(`${claim.id}: its recorded result is neither text nor null`);
    for (const key of ["formal", "numerical"]) if (typeof claim[key] !== "string" || !claim[key]) problems.push(`${claim.id}: no ${key} status`);
    if (typeof claim.biology?.status !== "string") problems.push(`${claim.id}: no biology status`);
    if (claim.page !== `lean/claims/${claim.id}.md`) problems.push(`${claim.id}: its page is not lean/claims/${claim.id}.md`);
    for (const name of new Set(claim.about || [])) named.set(name, [...(named.get(name) || []), claim.id]);
  }
  // The totals are the claims' own, each claim once: a claim that names several IDs is never counted twice.
  const totals = raw.totals || {};
  if (totals.claims !== ids.size) problems.push(`the totals say ${totals.claims} claims, and it holds ${ids.size}`);
  for (const key of ["formal", "numerical", "biology"]) {
    const counted = Object.fromEntries([...tally(claims, key)].sort(([a], [b]) => String(a).localeCompare(String(b))));
    const given = Object.fromEntries(Object.entries(totals[key] || {}).sort(([a], [b]) => a.localeCompare(b)));
    if (JSON.stringify(counted) !== JSON.stringify(given)) problems.push(`the totals by ${key} status are not its claims' own, each counted once`);
  }
  // The lookup is the claims' formal.about, and nothing else.
  const lookup = raw.named || {};
  const same = Object.keys(lookup).length === named.size && [...named].every(([name, list]) => JSON.stringify(lookup[name]) === JSON.stringify(list));
  if (!same) problems.push("the lookup is not the claims' own formal.about");
  return problems;
}

/** The claims of the file, joined to the Laws library's pieces by their full ID as the manifest declares it. */
export class Claims {
  constructor(raw) {
    const problems = problemsOf(raw);
    if (problems.length) throw new Error(`The Lean claims' file is not valid: ${problems.slice(0, 3).join("; ")}`);
    this.raw = raw;
    this.stamp = raw.stamp;
    this.index = raw.stamp.index;
    this.registry = raw.stamp.registry || { revision: null, dirty: null };
    this.categories = raw.categories || {};
    this.claims = raw.claims;
    this.byId = new Map(raw.claims.map((claim) => [claim.id, claim]));
    this.named = new Map(Object.entries(raw.named).map(([name, ids]) => [name, ids.map((id) => this.byId.get(id))]));
  }

  /** The claims that name a piece directly: its full declared ID, exactly as formal.about writes it. */
  of(piece) {
    const id = piece?.declared?.id;
    return (id && this.named.get(id)) || [];
  }

  /** What a claim is about: the pieces of the library it names, and the IDs it names that the library declares as no piece. */
  about(claim, library) {
    const pieces = [], others = [];
    const declared = declaredIds(library);
    for (const name of claim.about || []) (declared.has(name) ? pieces : others).push(declared.get(name) || name);
    return { pieces, others };
  }

  /** The counts over the library's pieces, each claim once. */
  overPieces(library) {
    const declared = declaredIds(library);
    const naming = [], several = [], none = [], others = [];
    for (const claim of this.claims) {
      const count = new Set((claim.about || []).filter((name) => declared.has(name))).size;
      if (count) naming.push(claim);
      if (count > 1) several.push(claim);
      if (!count) (claim.about?.length ? others : none).push(claim);
    }
    const pieces = [...declared.values()];
    const without = pieces.filter((piece) => !this.of(piece).length);
    return { naming, several, none, others, pieces: pieces.length, without };
  }
}

const declaredSets = new WeakMap();
/** The library's declared pieces by their full ID (the manifest's `id`): the one join to the index. */
function declaredIds(library) {
  if (!declaredSets.has(library)) declaredSets.set(library, new Map(library.pieces.filter((piece) => piece.declared?.id).map((piece) => [piece.declared.id, piece])));
  return declaredSets.get(library);
}

// ------------------------------------------------------------ reading the file, once per page

const states = new WeakMap();
/** The file beside the page; where there is no page to read it beside (a test, a tool), it is not read, and the card says so. */
const besidePage = (file) => (globalThis.document ? loadBeside(file) : Promise.reject(new Error("this page cannot fetch it: there is no page to read it beside")));
/**
 * The file's state for a page's scene: { status: "loading", ready }, { status: "ready", claims } or { status: "error",
 * message }. It is read once, the first time a card asks; a page that carries it in its scene (the standalone Laws
 * page) has it at once. A read that fails (loadBeside has asked again twice by then) stays failed while the page is
 * open: a card that is drawn again never asks again, so a missing file is never asked for in a loop.
 */
export function claimsState(scene, { load = besidePage } = {}) {
  if (!scene || typeof scene !== "object") return { status: "error", message: "the page has no scene to read it for" };
  let state = states.get(scene);
  if (state) return state;
  state = { status: "loading" };
  states.set(scene, state);
  const settle = (raw) => {
    try {
      Object.assign(state, { status: "ready", claims: new Claims(raw) });
    } catch (error) {
      Object.assign(state, { status: "error", message: error.message });
    }
  };
  if (scene.lean_claims) settle(scene.lean_claims);
  else
    state.ready = Promise.resolve()
      .then(() => load(CLAIMS_FILE))
      .then(settle, (error) => Object.assign(state, { status: "error", message: error?.message || String(error) }));
  return state;
}

/** The file's state for a page's scene as it stands, without reading it: for the List, which never asks for the file itself. */
export function claimsSeen(scene) {
  return (scene && typeof scene === "object" && states.get(scene)) || { status: "unread" };
}

// ------------------------------------------------------------ the words of a card

/**
 * A link to a file of the repository at a revision, by the page's own source address (scene meta's source_base_url): always
 * at that revision by its full hash, whichever revision or branch the page's own address names.
 */
export function linkAt(map, path, revision) {
  const base = map?.source_base_url;
  const at = /\/blob\/[^/]+\/$/;
  return base && at.test(base) && isRevision(revision) ? base.replace(at, `/blob/${revision}/`) + path : null;
}

/**
 * The links a claim's recorded result holds, as its Markdown writes them ([words](address)), each by its own words: a full
 * address as written (the Lean project's own), and one relative to the claim's page read in lean/claims/ at the commit lean/
 * was read at. One that names no file of the repository there is left out; the words themselves are shown as written.
 */
export function wordsLinks(map, claim, revision) {
  const links = [];
  for (const [, text, address] of (hasResult(claim) ? claim.result : "").matchAll(/\[([^\]]+)\]\(([^)\s]+)\)/g)) {
    if (/^https:\/\//.test(address)) {
      links.push({ text, url: address });
      continue;
    }
    if (/^[a-z][a-z0-9+.-]*:/i.test(address) || address.startsWith("/")) continue;
    const [file, anchor] = address.split("#");
    const parts = ["lean", "claims"];
    let inside = true;
    for (const part of file.split("/")) {
      if (part === "..") inside = parts.pop() !== undefined && inside;
      else if (part && part !== ".") parts.push(part);
    }
    const url = inside && parts.length ? linkAt(map, parts.join("/"), revision) : null;
    if (url) links.push({ text, url: anchor ? `${url}#${anchor}` : url });
  }
  return links;
}

const plural = (count, one, many = `${one}s`) => `${count.toLocaleString("en-US")} ${count === 1 ? one : many}`;
const manifestShort = (library) => library.manifest.short;

/** The words for what a claim is about: the pieces it names, or that it names no piece of the manifest, and which IDs it names that are not pieces. */
export function aboutWords(claims, claim, library) {
  const { pieces, others } = claims.about(claim, library);
  const notPieces = others.length ? `${others.join(", ")}, which the engine's declarations at main ${manifestShort(library)} do not list as ${others.length === 1 ? "a piece" : "pieces"}` : "";
  if (pieces.length) return `${pieces.map((piece) => piece.id).join(", ")}${notPieces ? `; and ${notPieces}` : ""}`;
  return others.length ? `No piece of the manifest. It names ${notPieces}.` : "No piece of the manifest: its index entry names none.";
}

/**
 * One claim as a line of a list: its title (opening its own card), its three answers, and a link to its page in the Lean project.
 * A failed claim says that the claim's check failed and gives its recorded result whole, as the Lean project's words; no piece
 * is said to have failed. Only where no result is recorded does it say that its comparisons do not say which piece failed.
 */
function claimItem(claims, claim, map, { about = null, manifest = null } = {}) {
  const url = linkAt(map, claim.page, claims.index.revision);
  const ran = severalRan(claim);
  const recorded = claim.numerical === "failed" && hasResult(claim);
  return {
    label: claim.title,
    open: claimPageId(claim.id),
    lines: [answersLine(claim), ...(manifest ? [testedLine(claim, manifest)] : []), ...(ran.length ? [`${severalWords(ran)}.`] : []), ...(about ? [`About: ${about}`] : []), ...(recorded ? [FAILED_LINE] : [])],
    ...(recorded ? { note: claim.result } : {}),
    links: url ? [{ text: `Its page in the Lean project, at ${claims.index.short}`, url }] : [],
    claim: claim.id,
  };
}

const listItem = (claims) => ({ label: LIST_TITLE, open: LIST_ID, detail: `${plural(claims.claims.length, "claim")}, each with what it is about` });

/** What a card says while the file is read, or where it could not be: never that no claim is listed. */
function waiting(state) {
  if (state.status === "loading") return { items: [{ label: "Reading the Lean project's index…" }], pending: state.ready || null };
  return { items: [{ label: "The Lean project's index could not be read", detail: `${state.message}. Open the page again to try once more.` }], pending: null };
}

/**
 * A declared piece's part of its card on the Lean project's proofs: a section of its own, after its facts and apart from
 * its status, with each claim that names it directly, or "No direct Lean claim listed". `state` is claimsState's.
 */
export function proofsPart(state, piece, map, manifest = null) {
  if (state.status !== "ready") {
    const { items, pending } = waiting(state);
    return { section: { title: PROOFS_TITLE, items, count: false }, pending };
  }
  const claims = state.claims;
  const own = claims.of(piece);
  const from = `From its index (lean/claims.json), as the viewer read lean/ at ${claims.index.short}. The Lean inventory was made from ${inventoryShort(claims, manifest)}. Each claim's line gives each of its comparisons apart, with the engine revision it was tested at and the revision that records its result.`;
  if (!own.length) {
    return {
      section: {
        title: PROOFS_TITLE,
        note: from,
        count: false,
        items: [{ label: NO_DIRECT, detail: `The index names no claim about ${piece.declared.id} in formal.about.` }, listItem(claims)],
      },
      pending: null,
    };
  }
  const numerical = tallyWords(tally(own, "numerical"), "numerical");
  const note = `${from} ${plural(own.length, "claim names", "claims name")} this piece directly. In Lean: ${tallyWords(tally(own, "formal"), "formal")}. Numerical checks: ${numerical}. Each line keeps the proof, the numerical check and the biology apart.`;
  const items = own.map((claim) => claimItem(claims, claim, map, { manifest }));
  return { section: { title: PROOFS_TITLE, note, count: false, shown: items.length + 1, items: [...items, listItem(claims)] }, pending: null };
}

/** A card that waits on the file: the list or a claim, before the file is read or where it could not be. */
function waitingCard(state, id, label) {
  const { items, pending } = waiting(state);
  return { id, label, kind: "claim", eyebrow: "Laws library · the Lean project's claims", status: null, chips: [], plain: null, facts: [], sections: [{ title: PROOFS_TITLE, items, count: false }], sources: [], pending };
}

/** The biology totals, the open ones with evidence recorded said apart, never as support. */
function biologyTotals(list) {
  const open = new Set(list.filter((claim) => claim.biology?.status === "open" && claim.biology.evidence?.length).map((claim) => claim.id)).size;
  const words = tallyWords(tally(list, "biology"), "biology");
  return open ? words.replace(/^([\d,]+ open)/, `$1 (${open.toLocaleString("en-US")} of them with evidence recorded)`) : words;
}

/**
 * The three revisions, said apart, and the commit lean/ was read at, as facts of the list and of a claim's card: the engine
 * shown here (the manifest's); the Lean inventory's, lean/registry.json's own, the engine revision the Lean project took its
 * list of laws and operators and its source lines from, never to be taken for the engine shown or for a check; the commit the
 * viewer read lean/ at, which is no check run. Each comparison's own revisions are said with its claim.
 */
const sameEngine = (claims, manifest) => isRevision(manifest?.revision) && claims.registry?.revision === manifest.revision;
const shownWords = (claims, manifest) => (sameEngine(claims, manifest) ? "the same revision as the engine shown here" : "not the engine shown here");
const registryWords = (claims, manifest) => (claims.registry?.revision ? `engine ${claims.registry.revision.slice(0, 8)}, ${claims.registry.dirty === true ? "its tree with changes" : claims.registry.dirty === false ? "its tree with no changes" : "its tree's state not recorded"} (lean/registry.json's revision): the engine the Lean project took its inventory of laws and operators and its source lines from; ${shownWords(claims, manifest)}, and not when a check ran` : "not recorded: lean/registry.json states no revision");
/** The Lean inventory's revision in a few words, for a piece's part: what it is, and whether it is the engine shown here. */
const inventoryShort = (claims, manifest) => (claims.registry?.revision ? `engine ${claims.registry.revision.slice(0, 8)} (lean/registry.json's revision)${manifest?.revision ? `, ${shownWords(claims, manifest)}` : ""}` : "an engine revision lean/registry.json does not record");
const revisionFacts = (claims, library) => [
  ["The engine shown here", `main ${manifestShort(library)}: the engine's declarations this library is made from`],
  ["The Lean inventory was made from", registryWords(claims, library.manifest)],
  ["The viewer read lean/ at", `${claims.index.short}, the newest commit that changed lean/; the claims' words and their links are as that commit holds them, and reading it again runs no check`],
];

/** The list of every claim of the index, by its topic, each saying what it is about; those that name no piece first. */
export function describeList(library, state, map) {
  if (state.status !== "ready") return waitingCard(state, LIST_ID, LIST_TITLE);
  const claims = state.claims;
  const over = claims.overPieces(library);
  const kinds = over.without;
  const engines = new Set(claims.claims.flatMap((claim) => (claim.comparisons || []).map((comparison) => comparison.engine_revision).filter(isRevision)));
  const facts = [
    ...revisionFacts(claims, library),
    ["The numerical checks ran at", `each comparison's own engine and record revisions, given with its claim: ${plural(engines.size, "engine revision")} among them`],
    ["Claims", plural(claims.claims.length, "claim")],
    ["In Lean", tallyWords(tally(claims.claims, "formal"), "formal")],
    ["Numerical checks", tallyWords(tally(claims.claims, "numerical"), "numerical")],
    ["Biology", biologyTotals(claims.claims)],
    ["Naming pieces of the manifest", `${plural(over.naming.length, "claim")}, ${over.several.length.toLocaleString("en-US")} of them several pieces; each counted once`],
    ["Naming no piece of the manifest", `${plural(over.none.length + over.others.length, "claim")}: ${over.none.length.toLocaleString("en-US")} name no ID, ${over.others.length.toLocaleString("en-US")} only IDs the engine's declarations at main ${manifestShort(library)} do not list as pieces`],
    ["Pieces named by a claim", `${(over.pieces - kinds.length).toLocaleString("en-US")} of the ${over.pieces.toLocaleString("en-US")} the declarations list at main ${manifestShort(library)}`],
  ];
  const item = (claim) => claimItem(claims, claim, map, { about: aboutWords(claims, claim, library), manifest: library.manifest });
  const loose = [...over.others, ...over.none];
  const sections = [{ title: "Naming no piece of the manifest", items: loose.map(item), shown: loose.length }];
  const topics = new Map();
  for (const claim of claims.claims) topics.set(claim.category, [...(topics.get(claim.category) || []), claim]);
  for (const [topic, list] of topics) sections.push({ title: claims.categories[topic] || topic || "No topic given", items: list.map(item) });
  return {
    id: LIST_ID,
    label: LIST_TITLE,
    kind: "claims",
    eyebrow: "Laws library · the Lean project's claims",
    status: null,
    chips: [],
    plain: `Every claim of the Lean proofs project's index (lean/claims.json), as the viewer read lean/ at ${claims.index.short}; reading the index again runs no check, and each numerical check ran at the engine revision its comparison names. A claim names the pieces it is about in formal.about, and some name none. Its proof, its numerical check against the engine and its biology are three answers, kept apart; none of them is a level of the engine. The List finds a claim by a word of its title, a piece's ID or name, or its answers: "failed numerically", "biology disagrees".`,
    facts,
    sections,
    opens: kinds.length ? [{ title: "Pieces with no direct claim", items: kinds.map((piece) => ({ id: `laws:${piece.id}`, label: piece.id, swatch: "laws-declared" })), count: kinds.length }] : [],
    sources: [{ path: "lean/claims.json", revision: claims.index.revision, where: `the Lean project's index, at ${claims.index.short}` }],
    pending: null,
  };
}

/** One claim's own card: its three answers as facts, each comparison with its own revisions, the biological evidence as the index states it, the pieces it names. */
export function describeClaim(library, state, id, map) {
  const address = claimPageId(id);
  if (state.status !== "ready") return waitingCard(state, address, id);
  const claims = state.claims;
  const claim = claims.byId.get(id);
  if (!claim) {
    return { id: address, label: id, kind: "claim", eyebrow: "Laws library · the Lean project's claims", status: null, chips: [], plain: `The Lean project's index, as the viewer read lean/ at ${claims.index.short}, lists no claim ${id}.`, facts: [], sections: [], opens: [{ title: "Every claim", items: [{ id: LIST_ID, label: LIST_TITLE, swatch: CLAIM_SWATCH }], count: null }], sources: [] };
  }
  const { pieces } = claims.about(claim, library);
  const biology = claim.biology || {};
  const facts = [
    ["Claim", claim.id],
    ["Lean proof", formalWords(claim.formal)],
    ["Numerical check", numericalWords(claim.numerical)],
    ["Biology", biologyLine(biology)],
    ["About", aboutWords(claims, claim, library)],
    ["Its numerical checks ran at", ranWords(claim)],
    ...revisionFacts(claims, library),
  ];
  if (biology.observable) facts.push(["Biological observable", biology.unit ? `${biology.observable} (${biology.unit})` : biology.observable]);
  // Where a failed check has no recorded result, and only there, a comparison that ran several pieces says that it does not say which failed.
  const unsaid = claim.numerical === "failed" && !hasResult(claim);
  const comparisons = (claim.comparisons || []).map((comparison) => ({
    label: comparison.id,
    code: true,
    detail: [
      comparison.kind === "engine" ? "against the engine" : comparison.kind === "reference" ? "against a reference" : comparison.kind ? `of kind ${comparison.kind}` : null,
      isRevision(comparison.engine_revision) ? `tested at engine ${comparison.engine_revision.slice(0, 8)}` : "no engine revision recorded",
      isRevision(comparison.record_revision) ? `recorded at ${comparison.record_revision.slice(0, 8)}` : "no record revision recorded",
    ].filter(Boolean).join(", "),
    lines: (comparison.pieces || []).length
      ? [`It ran ${comparison.pieces.join(", ")}.`, ...(unsaid && comparison.pieces.length > 1 ? [`The claim's check failed, and this comparison does not say which of these ${comparison.pieces.length} pieces failed.`] : [])]
      : [],
  }));
  const evidence = (biology.evidence || []).map((work) => ({
    label: work.citation || "A cited work",
    lines: [work.uncertainty ? `Its stated uncertainty: ${work.uncertainty}` : null, work.assessment ? `Its assessment: ${work.assessment}` : null].filter(Boolean),
    links: [work.doi ? { text: `doi:${work.doi}`, url: `https://doi.org/${work.doi}` } : null, work.url ? { text: work.url.replace(/^https:\/\//, ""), url: work.url } : null].filter(Boolean),
  }));
  const url = linkAt(map, claim.page, claims.index.revision);
  const sections = [
    resultSection(claims, claim, map, url),
    { title: "Numerical comparisons", note: `Each with the engine revision it was tested at and the revision that records its result; the engine shown here is main ${library.manifest.short}. Nothing here says whether a result holds at another revision.`, items: comparisons, shown: comparisons.length },
  ];
  // Biology as the index states it: its finding, each cited work with its stated uncertainty and assessment, its pairs of studies.
  const stated = [
    ...(biology.finding ? [{ label: "Its finding", detail: biology.finding }] : []),
    ...evidence,
    ...(biology.pairs ? [{ label: "Paired studies", detail: `${plural(biology.pairs, "pair")} of studies, compared on its page` }] : []),
  ];
  sections.push({ title: "Biology, as the index states it", count: false, shown: stated.length || 1, items: stated.length ? stated : [{ label: "No cited work", detail: "The index cites no work for it. Its page says what biology would measure." }] });
  return {
    id: address,
    label: claim.title,
    kind: "claim",
    eyebrow: `Lean claim · ${claims.categories[claim.category] || claim.category || "no topic given"}`,
    status: null,
    chips: [],
    plain: `A claim of the Lean proofs project, from its index (lean/claims.json) as the viewer read lean/ at ${claims.index.short}. Its proof in Lean, its numerical check against the engine and its biology are three answers, each its own; none of them is a level of the engine. Reading the index again runs no check: each numerical check ran at the engine revision its comparison names.`,
    facts,
    sections,
    opens: [
      { title: "Pieces it names", items: pieces.map((piece) => ({ id: `laws:${piece.id}`, label: piece.id, swatch: "laws-declared" })), count: pieces.length },
      { title: "Every claim", items: [{ id: LIST_ID, label: LIST_TITLE, swatch: CLAIM_SWATCH }], count: null },
    ],
    sources: [{ path: claim.page, revision: claims.index.revision, where: `its page in the Lean project, at ${claims.index.short}${url ? "" : " (no link: the page names no repository)"}` }],
    pending: null,
  };
}


/**
 * A claim's recorded result as its card gives it: the Lean project's words whole and unchanged, Markdown and all, its paragraphs
 * broken where the index breaks them; the revisions of the comparisons it was recorded for; a link to the full claim, its page in
 * the Lean project at the commit lean/ was read at; and the links its words hold. Where none is recorded, that is said.
 */
function resultSection(claims, claim, map, url) {
  const links = [...(url ? [{ text: `The full claim: its page in the Lean project, lean/claims/${claim.id}.md, at ${claims.index.short}`, url }] : []), ...wordsLinks(map, claim, claims.index.revision)];
  if (!hasResult(claim)) return { title: RESULT_TITLE, count: false, items: [{ label: "No recorded result", detail: `The Lean index, as the viewer read lean/ at ${claims.index.short}, records no numerical result for this claim.`, links }] };
  return {
    title: RESULT_TITLE,
    note: `Quoted whole and unchanged, Markdown and all, from this claim's numerical.result in lean/claims.json, as the viewer read lean/ at ${claims.index.short}. The words are the Lean project's: which piece gave which value is as they say, and the viewer decides nothing of its own from them.`,
    count: false,
    items: [{ label: "The Lean project's record", detail: `For its comparisons, each with its own revisions: ${ranWords(claim)}`, lines: claim.result.split("\n\n"), links }],
  };
}

/**
 * What the List finds a claim by: its title (its label) and ID, its topic, each ID it names and that ID's name in words
 * ("moving slot division"), and its three answers, said both ways ("numerical failed", "failed numerically", "biology
 * disagrees").
 */
export function claimWords(claim, claims) {
  const names = (claim.about || []).flatMap((id) => [id, id.replace(/^[a-z_]+\.[a-z_]+\./, "").replace(/@\d+$/, "").replace(/_/g, " ")]);
  const numerical = numericalWords(claim.numerical), biology = biologyWords(claim.biology?.status);
  return [claim.id, claims?.categories?.[claim.category], ...names, `proof ${formalWords(claim.formal)}`, `${formalWords(claim.formal)} in Lean`, `numerical ${numerical}`, `${numerical} numerically`, `biology ${biology}`, "Lean claim"].filter(Boolean).join(" ");
}

/** The list's entries for the List (the viewer's text list): the list itself, and each claim once the file is read. */
export function listEntries(state) {
  const entries = [{ id: LIST_ID, label: LIST_TITLE, swatch: CLAIM_SWATCH, keywords: "Lean proofs claims proved numerical check biology" }];
  if (state?.status === "ready")
    for (const claim of state.claims.claims)
      entries.push({ id: claimPageId(claim.id), label: claim.title, swatch: CLAIM_SWATCH, keywords: claimWords(claim, state.claims) });
  return entries;
}
