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

/** The key to the colours, while the picture wears them: null where the cell has no proteins by kind or they are out of sight, and while colour says something else. */
export function proteinKey(lens) {
  const crowd = lens.cells?.[lens.sizeMode]?.crowd, part = crowd?.part;
  if (!part?.jobs || part.dim || part.seen === false || lens.selected) return null;
  const { kinds } = crowd, given = (lens.cellType?.parts || lens.species.cell.parts).ribosomes, jobs = jobsOf(kinds);
  const step = 10 ** Math.max(0, Math.floor(Math.log10(Math.max(...jobs.map(({ copies }) => copies)))) - 2); // estimates, all rounded alike: the largest to three digits
  return {
    title: "Proteins by job",
    lead: "Estimated copies in one cell",
    rows: jobs.map(({ label, token, copies }) => ({ label, token, count: said(Math.round(copies / step) * step) })),
    ribosomes: { label: "Ribosomes", token: "bio-ribosome", count: `about ${said(given)}, counted` },
    words: `A slice ${Math.round(crowd.depth)} nm deep. Each protein is a plain globule sized from its length, alone and placed by chance. ${kinds.no_estimate} of the ${kinds.of} kinds have no estimate and are left out.${kinds.ribosomal ? " The ribosomes hold their own proteins." : ""}`,
    more: "How they are drawn",
    open: "scale.cell",
  };
}

/** The protein a press or the pointer met (Stage.pick's answer), as its card says it: null for anything else, and while they step back. */
export function proteinNamed(lens, hit) {
  const marks = hit?.object?.userData.marks, mark = marks?.[hit.object.userData.met], crowd = lens.cells?.[lens.sizeMode]?.crowd, part = crowd?.part;
  if (!mark || !part || part.dim || !part.meshes.includes(hit.object)) return null;
  const { kinds } = crowd, [name, copies, length, job] = kinds.columns.slice(0, 4).map((column) => mark.kind[kinds.columns.indexOf(column)]);
  const within = lens.model.get(hit.id);
  return {
    mark, name,
    job: kinds.jobs.find((item) => item.id === job)?.label, token: part.jobs ? mark.token : null,
    copies: `${copies < 10 ? "Fewer than 10" : `About ${about(copies)}`} in one cell, estimated`,
    size: `${said(length)} amino acids, ${acrossOf(length).toPrecision(2)} nm across`,
    source: whose(lens.species.sources, kinds.sources),
    within: within ? { id: within.id, label: within.label } : null,
  };
}

/** What the cell's panel says of the slice, in full: pairs of a name and its words, for "As drawn". */
export function proteinPanel(crowd, parts) {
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
