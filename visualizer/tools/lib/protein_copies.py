"""How many copies of each protein a cell holds, read from a paper's own table, for the cell drawn to scale
(schema/SPECIES_SHAPES.md, "The cell's proteins by kind").

    sheet(path, name)      a sheet of an .xlsx, or of one inside a .zip, as rows of text (the standard library alone)
    joined(rows, own)      a table's copies, each joined to the one entry of the species' proteome that its row names
    job_of(terms)          which of the five jobs a protein's Gene Ontology terms give it, the first that fits
    kinds(...)             `cell.parts.proteins.kinds`: a row for each kind, and what is left out, counted
    dump_rows(...)         a file's text with its rows one to a line
    compared(own, other)   how far another study's shares lie from these, over the proteins both give

Nothing here names a species, and nothing is guessed: a protein with no number is counted as one with none.
"""

import io
import json
import math
import re
import statistics
import xml.etree.ElementTree as ET
import zipfile

MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
LINKS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

# The jobs the proteins are coloured by, in the order they are asked, which is the key's: a protein has the first of which it carries
# a Gene Ontology term, itself or a narrower one. The ids are those of the other cell filled by kind (tools/build_syn3a_atlas.py),
# whose classes are its own paper's.
JOBS = [
    ("making", "Making proteins", ["GO:0006412", "GO:0006418", "GO:0042254", "GO:0006457", "GO:0015031"]),
    ("energy", "Sugar and energy", ["GO:0006091", "GO:0005975", "GO:0006099", "GO:0015986"]),
    ("building", "Building blocks", ["GO:0006520", "GO:0009117", "GO:0008610", "GO:0016042", "GO:0006766", "GO:0006730", "GO:0009252", "GO:0006790"]),
    ("transport", "Transport", ["GO:0055085", "GO:0006810"]),
    ("genes", "DNA and RNA", ["GO:0006259", "GO:0006351", "GO:0006355", "GO:0016070", "GO:0030261"]),
]
OTHER = ("other", "Other or unknown")
# What the ontology calls each of those terms: the build stops if a term has another name than the one it was chosen by.
CALLED = {
    "GO:0006412": "translation", "GO:0006418": "tRNA aminoacylation for protein translation", "GO:0042254": "ribosome biogenesis", "GO:0006457": "protein folding", "GO:0015031": "protein transport",
    "GO:0006091": "generation of precursor metabolites and energy", "GO:0005975": "carbohydrate metabolic process", "GO:0006099": "tricarboxylic acid cycle", "GO:0015986": "proton motive force-driven ATP synthesis",
    "GO:0006520": "amino acid metabolic process", "GO:0009117": "nucleotide metabolic process", "GO:0008610": "lipid biosynthetic process", "GO:0016042": "lipid catabolic process", "GO:0006766": "vitamin metabolic process", "GO:0006730": "one-carbon metabolic process", "GO:0009252": "peptidoglycan biosynthetic process", "GO:0006790": "sulfur compound metabolic process",
    "GO:0055085": "transmembrane transport", "GO:0006810": "transport",
    "GO:0006259": "DNA metabolic process", "GO:0006351": "DNA-templated transcription", "GO:0006355": "regulation of DNA-templated transcription", "GO:0016070": "RNA metabolic process", "GO:0030261": "chromosome condensation",
}
KIND_COLUMNS = ["name", "copies", "length", "job", "side"]


def sheet(path, name, inside=()):
    """The rows of one sheet, each cell as its text, None where it is empty; `inside`: where the workbook lies in archives, the end of
    each one's name in the one before it, the workbook's own last."""
    book = zipfile.ZipFile(path)
    for end in inside:
        held = [item for item in book.namelist() if item.endswith(end)]
        if len(held) != 1:
            raise SystemExit(f"{len(held)} files of the archive end in {end!r}, not one")
        book = zipfile.ZipFile(io.BytesIO(book.read(held[0])))
    links = {item.get("Id"): item.get("Target") for item in ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))}
    target = {item.get("name"): links[item.get(LINKS + "id")] for item in ET.fromstring(book.read("xl/workbook.xml")).iter(MAIN + "sheet")}[name]
    shared = ["".join(text.text or "" for text in item.iter(MAIN + "t")) for item in ET.fromstring(book.read("xl/sharedStrings.xml"))] if "xl/sharedStrings.xml" in book.namelist() else []
    out = []
    for row in ET.fromstring(book.read(target.lstrip("/") if target.startswith("/") else "xl/" + target)).iter(MAIN + "row"):
        cells = {}
        for cell in row:
            at = 0
            for letter in re.match(r"[A-Z]+", cell.get("r")).group():
                at = at * 26 + ord(letter) - 64
            value, kind = cell.find(MAIN + "v"), cell.get("t")
            text = "".join(part.text or "" for part in cell.iter(MAIN + "t")) if kind == "inlineStr" else None if value is None else shared[int(value.text)] if kind == "s" else value.text
            if text is not None:
                cells[at - 1] = text
        out.append([cells.get(at) for at in range(max(cells) + 1)] if cells else [])
    return out


def number(text):
    """A cell's number, or None where it holds an error, a word or nothing: a table's `#VALUE!` is no zero."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def joined(rows, own, ids, value):
    """The copies of a table whose column `ids` names each row's UniProt entries, `;` between them: {entry: copies}, for rows that name one
    entry of the species' proteome (`own`), and what the others hold: rows with no number, with no such entry, with several."""
    copies, left = {}, {"no_number": 0, "no_entry": [0, 0.0], "several": [0, 0.0]}
    for row in rows:
        held = number(row[value] if len(row) > value else None)
        if held is None:
            left["no_number"] += 1
            continue
        found = {accession for accession in re.split(r"[;,\s]+", row[ids] or "") if accession in own}
        if len(found) != 1:
            slot = left["several" if found else "no_entry"]
            slot[0] += 1
            slot[1] += held
            continue
        accession = found.pop()
        if accession in copies:
            raise SystemExit(f"{accession} stands in two rows of the table with a number each")
        copies[accession] = held
    return copies, left


def job_of(terms):
    return next((job for job, _, asked in JOBS if any(term in terms for term in asked)), OTHER[0])


def terms_checked(terms):
    for _, _, asked in JOBS:
        for term in asked:
            if terms.get(term, {}).get("name") != CALLED[term]:
                raise SystemExit(f"the ontology calls {term} {terms.get(term, {}).get('name')!r}, not {CALLED[term]!r}: choose the jobs' terms again")


def rounded(value):
    """A copy number to three digits, as sure as such an estimate is at the most."""
    value = float(f"{value:.3g}")
    return int(value) if value == int(value) else value


def kinds(entries, copies, side_of, terms_of, ribosomal, named):
    """The rows, the most copies first, and what they leave out. `ribosomal`: the entries of the ribosome's own proteins, which the ribosomes drawn hold."""
    rows = [[named(entry), rounded(copies[entry]), entries[entry]["length"], job_of(terms_of(entry)), side_of(entry)] for entry in sorted(set(copies) - set(ribosomal), key=lambda entry: (-copies[entry], entry))]
    held = [copies[entry] for entry in ribosomal if entry in copies]
    used = {row[3] for row in rows}
    return {
        "jobs": [{"id": job, "label": label} for job, label in [*((job, label) for job, label, _ in JOBS), OTHER] if job in used],
        "columns": KIND_COLUMNS,
        "rows": rows,
        "of": len(entries),
        "no_estimate": len(entries) - len(copies),
        "ribosomal": {"kinds": len(ribosomal), "estimated": len(held), "copies": round(sum(held)), "median": round(statistics.median(held))},
    }


def together(table, rows, name_of, measures):
    """The machines whose chains stand together, as `cell.parts.proteins.kinds.together` has them: each chain a kind of `rows` at the middle
    that the viewer's own measure of a Protein Data Bank entry gives it, and as many machines as the scarcest of its kinds makes up."""
    copies = {row[0]: row[1] for row in rows}
    out = []
    for item in table:
        measured = json.loads((measures / item["measure"]).read_text(encoding="utf-8"))["measured"][item["entry"]]
        chains = [[name_of(item["genes"][chain["entity"]]), *chain["centre_nm"]] for chain in measured["chains"] if chain["entity"] in item["genes"]]
        missing = {name for name, *_ in chains} - set(copies)
        if missing or {chain["entity"] for chain in measured["chains"]} < set(item["genes"]):
            raise SystemExit(f"{item['id']}: {', '.join(sorted(missing)) or 'an entity of its entry'} has no copies in the table")
        made = min(copies[name] // sum(1 for other in chains if other[0] == name) for name, *_ in chains)
        out.append({**{key: item[key] for key in ("id", "label", "plural", "piece", "up") if key in item}, "entry": item["entry"].split("-")[0], "copies": int(made), "chains": chains, "sources": [f"pdb{item['entry'].split('-')[0].lower()}"]})
    return out


def compared(own, other):
    """Two studies of unlike cells set beside each other by shares alone: of the proteins both give, each one's part of their sum. How many
    they are, how far apart the two are at the middle and for nine in ten, as times, and how they go together (r of the logarithms)."""
    both = sorted(entry for entry in own if other.get(entry, 0) > 0)
    a, b = sum(own[entry] for entry in both), sum(other[entry] for entry in both)
    x, y = [math.log10(own[entry] / a) for entry in both], [math.log10(other[entry] / b) for entry in both]
    apart = sorted(abs(p - q) for p, q in zip(x, y))
    mx, my = sum(x) / len(both), sum(y) / len(both)
    r = sum((p - mx) * (q - my) for p, q in zip(x, y)) / math.sqrt(sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y))
    return {"proteins": len(both), "median_fold": round(10 ** apart[len(both) // 2], 1), "nine_in_ten_fold": round(10 ** apart[int(0.9 * len(both))], 1), "r": round(r, 2)}


def dump_rows(data, rows, put, name):
    """Data as text with its `rows` one to a line, so that a change shows as the lines it touches: `put` gives the data with a mark where they stand."""
    text = json.dumps(put("@rows@"), indent=1, ensure_ascii=False)
    if text.count('"@rows@"') != 1:
        raise SystemExit(f"the {name} cannot be written one row to a line")
    head, tail = text.split('"@rows@"')
    pad = " " * (len(head.rsplit("\n", 1)[-1]) - len(head.rsplit("\n", 1)[-1].lstrip()))
    text = head + "[\n" + ",\n".join(pad + " " + json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows) + "\n" + pad + "]" + tail + "\n"
    if json.loads(text) != json.loads(json.dumps(data)):
        raise SystemExit(f"the {name} were not written as they were built")
    return text
