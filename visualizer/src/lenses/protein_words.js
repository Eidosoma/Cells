// What the page says of a cell's own proteins, where its picture to scale is filled with them by kind (parts/proteins.js;
// schema/SPECIES_SHAPES.md, "The cell's proteins by kind"): the key's rows and words, the name of the one under the pointer, and
// the longer words of the cell's panel. Every number is the species' file's or a count of what was drawn; the words of a
// protein say "estimated" and those of a ribosome "counted", since that is how each is known.

import { acrossOf, jobTokens, inMembrane } from "./parts/proteins.js";

const said = (value) => value.toLocaleString("en-US");
const about = (value, digits = 2) => said(Number(value.toPrecision(digits)));
const sum = (rows, at) => rows.reduce((total, row) => total + row[at], 0);
/** Who estimated the copies, as the source's own text begins: "Breuer and others (2019)". */
const whose = (sources, keys) => (keys || []).map((key) => /^.*?\(\d{4}\)/.exec(sources?.[key]?.text || "")?.[0]).filter(Boolean).join("; ");

/** The jobs in the file's order: each its label, its colour's token, and how many kinds and copies have it. */
function jobsOf(kinds) {
  const job = kinds.columns.indexOf("job"), copies = kinds.columns.indexOf("copies"), tokens = jobTokens(kinds);
  return kinds.jobs.map(({ id, label }) => {
    const rows = kinds.rows.filter((row) => row[job] === id);
    return { id, label, token: tokens.get(id), kinds: rows.length, copies: sum(rows, copies) };
  });
}

/** Where a protein stands in a cell of two membranes, by its side: a cell of one says no more than the shelves do. */
const STANDS = {
  outside: "on the outer membrane's outer face", outer: "in the outer membrane", "on outer": "on the outer membrane's inner face", between: "between the two membranes",
  in: "in the inner membrane", inside: "inside the cell", "not known": "its side is not known: drawn inside the cell",
};
const capital = (text) => text[0].toUpperCase() + text.slice(1);
/** The cell that the copies stand for, where the file tells it: another than the one drawn. */
const cellOf = (parts) => parts?.proteins?.counted_in ?? null;

/** The key to the colours, while the picture wears them: null where the cell has no proteins by kind or they are out of sight, and while colour says something else. */
export function proteinKey(lens) {
  const crowd = lens.cells?.[lens.sizeMode]?.crowd, part = crowd?.part;
  if (!part?.jobs || part.dim || part.seen === false || lens.selected) return null;
  const { kinds } = crowd, parts = lens.cellType?.parts || lens.species.cell.parts, jobs = jobsOf(kinds), grown = cellOf(parts), own = kinds.ribosomal?.drawn;
  const step = 10 ** Math.max(0, Math.floor(Math.log10(Math.max(...jobs.map(({ copies }) => copies)))) - 2); // estimates, all rounded alike: the largest to three digits
  return {
    title: "Proteins by job",
    lead: grown ? `Estimated copies in one ${grown.strain} cell` : "Estimated copies in one cell",
    rows: jobs.map(({ label, token, copies }) => ({ label, token, count: said(Math.round(copies / step) * step) })),
    ribosomes: { label: "Ribosomes", token: "bio-ribosome", count: own ? `about ${about(kinds.ribosomal.median, 3)}` : `about ${said(parts.ribosomes)}, counted` },
    words: `A slice ${Math.round(crowd.depth)} nm deep. Each protein is a ${crowd.many ? "ball" : "plain globule"} sized from its length, ${crowd.many?.machines.length ? `placed by chance; ${crowd.many.machines.length} kinds of machine stand whole` : "alone and placed by chance"}. ${said(kinds.no_estimate)} of the ${said(kinds.of)} kinds have no estimate and are left out.${own ? " As many ribosomes as their own proteins say." : kinds.ribosomal ? " The ribosomes hold their own proteins." : ""}${parts.proteins.totals?.this === "the most" ? " Other studies count fewer." : kinds.compared?.length ? " Other studies give other numbers." : ""}`,
    more: "How they are drawn",
    open: "scale.cell",
  };
}

/** The protein a press or the pointer met (Stage.pick's answer), as its card says it: null for anything else, and while they step back. */
export function proteinNamed(lens, hit) {
  const marks = hit?.object?.userData.marks, mark = marks?.[hit.object.userData.met], crowd = lens.cells?.[lens.sizeMode]?.crowd, part = crowd?.part;
  if (!mark || !part || part.dim || !part.meshes.includes(hit.object)) return null;
  const { kinds } = crowd, [name, copies, length, job, side] = kinds.columns.slice(0, 5).map((column) => mark.kind[kinds.columns.indexOf(column)]);
  const within = lens.model.get(hit.id);
  return {
    mark, name,
    job: kinds.jobs.find((item) => item.id === job)?.label, token: part.jobs ? mark.token : null,
    copies: `${copies < 10 ? "Fewer than 10" : `About ${about(copies)}`} in one cell, estimated`,
    size: `${said(length)} amino acids, ${acrossOf(length).toPrecision(2)} nm across`,
    ...((lens.cellType?.parts || lens.species.cell.parts).membranes === 2 ? { where: capital(STANDS[side]) } : {}),
    ...(mark.machine ? { stands: `In one ${mark.machine.label} (${mark.machine.piece}), where Protein Data Bank entry ${mark.machine.entry} has it` } : {}),
    source: whose(lens.species.sources, kinds.sources),
    within: within ? { id: within.id, label: within.label } : null,
  };
}

/** The same where the slab holds tens of thousands (parts/proteins_many.js), from copies that stand for another cell than the one drawn. */
function panelOfMany(crowd, parts, sources) {
  const { kinds, many } = crowd, [copies, side] = ["copies", "side"].map((name) => kinds.columns.indexOf(name)), own = kinds.ribosomal, grown = cellOf(parts), { totals } = parts.proteins;
  const unknown = kinds.rows.filter((row) => row[side] === "not known"), short = Object.keys(many.wanted).filter((where) => many.placed[where] < many.wanted[where]);
  const what = grown ? `The copies are the average of one ${grown.strain} cell of ${grown.volume_um3} µm³, ${grown.length_um} by ${grown.across_um} µm, grown in ${grown.medium} at ${grown.growth_per_hour} an hour. The rod drawn is smaller, so the slice holds what a slice of its size holds of that cell: the crowd is as dense as it was counted.` : "The slice holds its own share of them.";
  return [
    ["In a slab under the cut, to scale", `The cell's own proteins and its chromosome are drawn only in a slice ${Math.round(crowd.depth)} nm deep under the cut, as an electron tomogram shows a cell. ${said(many.count)} proteins of ${said(crowd.kindsDrawn)} kinds stand there, one ball for each: none stands for others. Which kinds stand in it is one draw by lot, in proportion to their estimated copies.`],
    ["Whose copies", `${what} The estimates of ${said(kinds.rows.length)} kinds come to ${about(sum(kinds.rows, copies) / 1e6)} million, and the ribosome's own proteins to ${about((own?.copies ?? 0) / 1e6)} million more (${whose(sources, kinds.sources)}).`],
    ...(kinds.compared?.length ? [["Sources that differ", `${totals ? `Of the ${totals.studies} studies that a review sets side by side (${whose(sources, [totals.source])}) this one counts ${totals.this}: they give from about ${about(totals.least)} to ${about(totals.most / 1e6)} million proteins in a cell, in other strains and media and by other ways of counting. ${totals.this === "the most" ? "So the slice may be drawn too full. " : ""}For single proteins: ` : ""}${kinds.compared.map((item) => `${item.who}, from cells ${item.cells}: of ${said(item.proteins)} proteins that both give, half have shares within ${item.median_fold} times of each other, and nine in ten within ${item.nine_in_ten_fold} times`).join(". ")}. So a protein's number is an estimate for one culture, and its order of size says more than its digits.`]] : []),
    ["Each protein", "A plain ball as large as its length makes it, placed by chance, so that none meets another or a ribosome. Its own shape is not drawn, nor what it binds to but in the machines below. Its colour is its job, by the Gene Ontology terms of its UniProt entry, and says nothing of what Cells models."],
    ...(many.machines.length ? [["Machines that stand whole", `${many.machines.map((item) => `${said(item.placed)} ${item.plural} (${item.piece}; entry ${item.entry})`).join(", ")}: each chain a ball where the viewer's own measure of that Protein Data Bank entry has its middle, so the balls of one machine overlap. There are as many as the scarcest of its chains makes up, and the chains left over stand singly. Other machines are not put together: for a part of them there is no estimate, or no measure here.`]] : []),
    ["Left out", `${said(kinds.no_estimate)} of the ${said(kinds.of)} kinds, which have no estimate here: many are rare, or not made in this culture.${own ? ` The ribosome's own ${own.kinds} kinds too: the ribosomes hold them.` : ""}${unknown.length ? ` ${said(unknown.length)} kinds whose side of the membranes is not known are drawn inside.` : ""}${short.length ? ` ${short.map((where) => `${said(many.wanted[where] - many.placed[where])} of the ${said(many.wanted[where])} that belong ${STANDS[where]}`).join(" and ")} found no room, standing singly.` : ""}`],
    ...(own?.drawn ? [["Ribosomes in the slice", `As many as the estimates of the ribosome's own proteins say: about ${about(own.median, 3)} copies in that cell, at the median of ${own.estimated} of them. The ${said(parts.ribosomes)} of the species' file, from another source, are what the Schematic picture draws.`]] : []),
    ...(kinds.nucleoid ? [["Round the chromosome", `The ribosomes stand outside the region that the chromosome fills${kinds.nucleoid.inside.length ? `, and the ${many.machines.filter((item) => kinds.nucleoid.inside.includes(item.id)).map((item) => item.plural).join(" and ")} inside it` : ""}, as seen in growing cells (${whose(sources, kinds.nucleoid.sources)}). That study saw the smaller, faster parts of ribosomes inside it too, which are not drawn. How large the region is here is the picture's choice.`]] : []),
  ];
}

/** What the cell's panel says of the slice, in full: pairs of a name and its words, for "As drawn". */
export function proteinPanel(crowd, parts, sources = {}) {
  if (crowd.coming) return [["In a slab under the cut, to scale", "The cell's own proteins are being put in their places."]];
  if (crowd.many) return panelOfMany(crowd, parts, sources);
  const { kinds } = crowd, side = kinds.columns.indexOf("side"), copies = kinds.columns.indexOf("copies"), own = kinds.ribosomal;
  const unknown = kinds.rows.filter((row) => row[side] === "not known").length, rim = kinds.rows.filter((row) => inMembrane(row[side]));
  return [
    ["In a slab under the cut, to scale", `The cell's own proteins and its chromosome are drawn only in a slice ${Math.round(crowd.depth)} nm deep under the cut, as an electron tomogram shows a cell. ${said(crowd.loose + crowd.held)} proteins of ${said(crowd.kindsDrawn)} kinds stand there: the slice's share of the ${about(sum(kinds.rows, copies), 3)} that the estimates of ${said(kinds.rows.length)} kinds come to, and of the ${about(sum(rim, copies))} in or on the membrane the share its ring of membrane has. Which kinds stand in it is one draw by lot, in proportion to their estimated copies in an average cell.`],
    ["Each protein", `A plain globule as large as its length makes it, alone, turned and placed by chance, so that none meets another or a ribosome. Neither its own shape nor what it binds to is drawn, and the lumps are the picture's own. Its colour is its job, and says nothing of what Cells models.`],
    ["Left out", `${kinds.no_estimate} of the ${kinds.of} kinds, which have no estimate.${own ? ` The ribosome's own ${own.kinds} kinds too: the ribosomes hold them.` : ""}${unknown ? ` ${unknown === 1 ? "One kind" : `${said(unknown)} kinds`} whose side of the membrane is not known ${unknown === 1 ? "is" : "are"} drawn inside.` : ""}`],
    ...(own ? [["Proteins estimated, ribosomes counted", `The two do not agree. The estimates of the ribosome's own proteins are about ${about(own.median)} copies at the median, where ${own.counted.map(said).join(" or ")} ribosomes were counted in the tomograms of ${own.counted_in}. The picture takes the ${said(parts.ribosomes)} of the species' file.`]] : []),
  ];
}

/** The jobs as a list for the same panel, each with its colour, its copies and its kinds. */
export const proteinJobs = (crowd) => jobsOf(crowd.kinds).map(({ label, token, copies, kinds }) => ({ label, token: crowd.part?.jobs ? token : null, detail: `about ${about(copies, 3)} copies in one cell, ${said(kinds)} kinds` }));
