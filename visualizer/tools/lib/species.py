"""The species the viewer can show: their levels, shapes and what Cells models of each.

Reads every file in data/species/ (schema/SPECIES.md) and the shape files beside them
(schema/SPECIES_SHAPES.md), checks each against the two contracts, and returns what the
scene carries. A breach is a warning, so a strict build fails; a file that cannot be
read is one warning and is left out. Nothing here is the engine's: the engine has no
species switch.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

FORMAT = "cells.visualizer.species@1"
SHAPE_FORMAT = "cells.visualizer.outline@1"
LEVELS = ["molecules", "cell", "tissue", "organ", "organism"]
FURTHER = ["tissue", "organ", "organism"]
# What Cells models of a species, in the ladder every entry of the switch shares (schema/ENTRIES.md): each word asks
# of the record all that the one before asks, and more; tools/lib/entries.py holds what each asks.
STATES = ["generic", "proposed", "planned", "designed", "modelled"]
PLACES = ["absent", "present"]
ORGANELLES = ["er", "golgi", "mitochondria", "chloroplasts", "vacuole"]
# What each structure needs a cell to hold, and the reason given where it does not: one table, read here and by
# src/lenses/cell_structures.js (data/parts/structures.json), keyed by the map's part names.
STRUCTURES = json.loads((Path(__file__).resolve().parents[2] / "data" / "parts" / "structures.json").read_text(encoding="utf-8"))
ANIMAL_ORGANELLES = list(STRUCTURES["nucleated_organelles"])  # what a cell with a nucleus holds where its file does not say
# The size and number of an organelle (schema/SPECIES_SHAPES.md): how many, how large, or what share of the cell it fills.
ORGANELLE_SIZE_KEYS = {"count", "volume_fl", "across_um", "share", "sources"}
# What a cell's shape may be, with what each kind must and may take.
CELL_KINDS = {
    "sphere": ({"across_um"}, set()),
    "capsule": ({"length_um", "across_um"}, {"tip_um"}),
    "prism": ({"sides", "height_um"}, {"across_um", "radius_um", "corner_um", "edge_um"}),
}
# `shelf`: organelles the Cell view does not draw and does not read, which stand on the Machines view's shelf alone (schema/MACHINE_CATALOGUE.md, "Organelles").
PARTS = {"membranes", "wall", "nucleus", "organelles", "chromosome_kbp", "ribosomes", "appendages", "wall_nm", "organelle_sizes", "envelope", "proteins", "ribosome", "shelf"}
ENVELOPE_KEYS = {"membrane_nm", "wall_nm", "outer_nm", "between_nm", "wall_to_outer_nm", "sources", "read"}  # the envelope's widths (schema/SPECIES_SHAPES.md)
PROTEIN_KEYS = {"count", "membrane", "outer", "sources", "membrane_from", "counted_in", "totals", "kinds"}  # how many protein molecules the cell holds
# Those molecules by kind, for a cell drawn to scale that is filled with them (schema/SPECIES_SHAPES.md, "The cell's proteins by kind").
TOGETHER_KEYS = {"id", "label", "plural", "piece", "entry", "copies", "chains", "sources"}  # and `up`, in a membrane
KINDS_KEYS = {"jobs", "columns", "rows", "of", "no_estimate", "ribosomal", "compared", "together", "nucleoid", "sources"}
KIND_COLUMNS = ["name", "copies", "length", "job", "side"]
KIND_SIDES = ("outside", "in", "inside", "not known")
# A cell of two membranes: between them, on the outer one's inner face, in it, and outside it.
KIND_SIDES_OF_TWO = ("outside", "outer", "on outer", "between", "in", "inside", "not known")
RIBOSOMAL_KEYS = {"kinds", "estimated", "copies", "median", "sources"}  # and either `counted` with `counted_in`, or `drawn`: "median"
COUNTED_KEYS = {"strain", "medium", "when", "volume_um3", "length_um", "across_um", "growth_per_hour", "sources"}  # the cell the copies stand for
TOTALS_KEYS = {"source", "studies", "least", "most", "this"}  # what studies set side by side by one source count in a cell, and where this one stands among them: `this`
COMPARED_KEYS = {"source", "who", "cells", "proteins", "median_fold", "nine_in_ten_fold", "r"}  # another study's shares beside these
JOBS_COLOURED = 5  # the job "other" beside them, drawn pale
KINDS_WITHIN = 0.01  # how far the rows' sum may stand from the count: a table's copies are rounded, the count is not
# A ribosome's measured size and shape, the viewer's own measure of a PDB entry (tools/measure_particle.py; schema/SPECIES_SHAPES.md)
RIBOSOME_KEYS = {"large", "small", "across_nm", "farthest_nm", "between_nm", "of", "entry", "beside", "measured", "sources", "note"}
# An appendage: a thread or a hair that stands out from the cell (schema/SPECIES.md, "Appendages are a general part").
APPENDAGE_KEYS = {"kind", "label", "count", "length_um", "width_nm", "where", "from", "base", "sources", "hook", "forms", "swims", "reversed", "changes"}
# A flagellum's forms and how they follow its motor (schema/SPECIES.md, "A flagellum's forms"): given all together or not at all.
FLAGELLUM_TURNING = ("hook", "forms", "swims", "reversed", "changes")
FORM_KEYS = {"id", "label", "hand", "radius_um", "across_um", "pitch_um", "sources"}
CHANGE_KEYS = {"leave_s", "dwell_s", "join_s", "from", "basis", "sources"}
APPENDAGE_KINDS = ("flagellum", "pilus")
APPENDAGE_WHERE = ("all over", "one pole", "both poles", "one side")
APPENDAGE_FROM = ("cell membrane", "inner membrane", "outer membrane")
LEVEL_FIELDS = {"id", "label", "shape", "note", "notes", "sources", "centre_um", "view", "label_um", "sheet_mark", "fade_in_um", "fade_out_um", "kept"}
PART_KINDS = {"loft", "lines", "discs"}


def holds_structure(parts, part):
    """Whether a cell with these parts holds the structure the map's part `part` is drawn at (None: no such structure)."""
    need = STRUCTURES["structures"].get(part)
    if need is None:
        return None
    if need["held_when"] == "nucleus":
        return bool(parts.get("nucleus"))
    organelles = parts.get("organelles")
    held = organelles if organelles is not None else (ANIMAL_ORGANELLES if parts.get("nucleus") else [])
    return need["held_when"].removeprefix("organelle:") in held
PATHS = re.compile(r"/(?:home|mnt|Users|tmp)/|[A-Za-z]:\\\\|\blocalhost\b")


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def positive(value):
    return number(value) and value > 0


DAY = re.compile(r"\d{4}-\d{2}-\d{2}$")


def ribosome_problems(block, sources):
    """What is wrong with a species' `cell.parts.ribosome` (schema/SPECIES_SHAPES.md): each subunit's size, centre and own axes
    (unit, square to each other, right-handed), the whole's sizes, whose ribosome and which entry, whose measure, its sources."""
    at = "cell.parts.ribosome"
    if not isinstance(block, dict) or set(block) - RIBOSOME_KEYS:
        return [f"{at} takes {', '.join(sorted(RIBOSOME_KEYS))}"]
    problems = []
    three = lambda value: isinstance(value, list) and len(value) == 3 and all(number(item) for item in value)  # noqa: E731
    for name in ("large", "small"):
        part = block.get(name)
        if not (isinstance(part, dict) and set(part) == {"across_nm", "centre_nm", "axes"} and three(part["across_nm"]) and all(item > 0 for item in part["across_nm"]) and three(part["centre_nm"])):
            problems.append(f"{at}.{name} is {{across_nm, centre_nm, axes}}: three sizes above zero, a centre and three axes")
            continue
        axes = part["axes"]
        if not (isinstance(axes, list) and len(axes) == 3 and all(three(axis) for axis in axes)):
            problems.append(f"{at}.{name}.axes is three axes of three numbers")
            continue
        dot = lambda a, b: sum(x * y for x, y in zip(a, b))  # noqa: E731
        square = all(abs(dot(axes[i], axes[j]) - (1 if i == j else 0)) < 2e-3 for i in range(3) for j in range(3))
        a, b, c = axes
        handed = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
        if not square or abs(handed - 1) > 5e-3:
            problems.append(f"{at}.{name}.axes are unit axes square to each other, in a right-handed frame")
    for key in ("across_nm", "farthest_nm"):
        if not (three(block.get(key)) and all(item > 0 for item in block[key])):
            problems.append(f"{at}.{key} is three sizes above zero")
    if not (number(block.get("between_nm")) and block["between_nm"] > 0):
        problems.append(f"{at}.between_nm is a distance above zero")
    for key in ("of", "entry", "measured"):
        if not (isinstance(block.get(key), str) and block[key].strip()):
            problems.append(f"{at}.{key} is a text: whose ribosome, which entry, and whose measure by which definition and tool")
    if isinstance(block.get("measured"), str) and not re.search(r"viewer's own measure", block["measured"]):
        problems.append(f"{at}.measured says that the measure is the viewer's own, never a value of the database")
    cited = block.get("sources")
    if not (isinstance(cited, list) and cited and all(key in sources for key in cited)):
        problems.append(f"{at}.sources names keys of the species' sources")
    return problems


def together_problems(block, at, text, cites):
    """The machines whose chains stand together: each chain a kind of the rows at a place in nanometres, all of them on one side, and no kind used up more than it has copies."""
    rows, problems, used, inner = {row[0]: row for row in block["rows"]}, [], {}, {"inside", "not known"}
    for item in block.get("together", []):
        given = item if isinstance(item, dict) else {}
        chains, name = given.get("chains"), given.get("id")
        if not (TOGETHER_KEYS <= set(given) <= TOGETHER_KEYS | {"up"} and all(text(given[key]) for key in ("id", "label", "plural", "piece", "entry")) and cites(given) and isinstance(given["copies"], int) and given["copies"] > 0
                and isinstance(chains, list) and len(chains) > 1 and all(isinstance(chain, list) and len(chain) == 4 and chain[0] in rows and all(number(value) for value in chain[1:]) for chain in chains)):
            problems.append(f"{at}: {name or 'an item'} takes {', '.join(sorted(TOGETHER_KEYS))}; its chains are two or more, each a name of the rows and a place in nanometres")
            continue
        sides = {rows[chain[0]][4] for chain in chains}
        if not (sides <= inner and "up" not in given or sides == {"outer"} and isinstance(given.get("up"), list) and len(given["up"]) == 3 and all(number(value) for value in given["up"])):
            problems.append(f"{at}: {name} stands inside the cell, or in its outer membrane and then says which way is out (`up`)")
        for chain in chains:
            used[chain[0]] = used.get(chain[0], 0) + given["copies"]
    return problems + [f"{at}: {name} is used {count} times, and has {rows[name][1]} copies" for name, count in used.items() if count > rows[name][1]]


def kinds_problems(block, proteins, parts, sources):
    """What is wrong with a species' `cell.parts.proteins.kinds` (schema/SPECIES_SHAPES.md): its jobs, each row (a name, copies, a
    length, a job and a side), what the rows leave out, that kinds and copies add up to what the file states, and its sources."""
    at = "cell.parts.proteins.kinds"
    if not isinstance(block, dict) or set(block) - KINDS_KEYS or not {"jobs", "columns", "rows", "of", "no_estimate", "sources"} <= set(block):
        return [f"{at} takes {', '.join(sorted(KINDS_KEYS))}, and only ribosomal, compared, together and nucleoid may be left out"]
    problems = []
    text = lambda value: isinstance(value, str) and bool(value.strip())  # noqa: E731
    whole = lambda value, least: isinstance(value, int) and not isinstance(value, bool) and value >= least  # noqa: E731
    cites = lambda item: isinstance(item.get("sources"), list) and item["sources"] and all(key in sources for key in item["sources"])  # noqa: E731
    two = parts.get("membranes") == 2
    sides = KIND_SIDES_OF_TWO if two else KIND_SIDES
    jobs = block["jobs"]
    if not (isinstance(jobs, list) and jobs and all(isinstance(job, dict) and set(job) == {"id", "label"} and text(job["id"]) and text(job["label"]) for job in jobs)):
        return [f"{at}.jobs is a list of jobs, each {{id, label}}"]
    ids = [job["id"] for job in jobs]
    if len(set(ids)) != len(ids) or len([key for key in ids if key != "other"]) > JOBS_COLOURED:
        problems.append(f"{at}.jobs is up to {JOBS_COLOURED} jobs of different ids, and one called other")
    if block["columns"] != KIND_COLUMNS:
        problems.append(f"{at}.columns is {', '.join(KIND_COLUMNS)}")
    rows = block["rows"]
    if not (isinstance(rows, list) and rows):
        return [*problems, f"{at}.rows is a list of kinds"]
    for index, row in enumerate(rows):
        if not (isinstance(row, list) and len(row) == len(KIND_COLUMNS)):
            problems.append(f"{at}.rows[{index}] is a name, copies, a length, a job and a side")
            continue
        name, copies, length, job, side = row
        if not text(name):
            problems.append(f"{at}.rows[{index}] has no name")
        if not positive(copies):
            problems.append(f"{at}.rows[{index}] ({name}): its copies are a number above zero; a kind with no estimate is counted in no_estimate")
        if not whole(length, 1):
            problems.append(f"{at}.rows[{index}] ({name}): its length is a whole number of residues above zero")
        if job not in ids:
            problems.append(f"{at}.rows[{index}] ({name}): {job!r} is not one of its jobs")
        if side not in sides:
            problems.append(f"{at}.rows[{index}] ({name}): its side is one of {', '.join(sides)}")
    if problems:
        return problems
    unused = [key for key in ids if not any(row[3] == key for row in rows)]
    if unused:
        problems.append(f"{at}.jobs names {', '.join(unused)}, which no row has")
    ribosomal = block.get("ribosomal", {"estimated": 0, "copies": 0})
    if "ribosomal" in block:
        counted = ribosomal.get("counted") if isinstance(ribosomal, dict) else None
        by = isinstance(ribosomal, dict) and (set(ribosomal) - RIBOSOMAL_KEYS)
        if by == {"drawn"} and ribosomal["drawn"] == "median":
            counted, ribosomal = [1], {**ribosomal, "counted_in": "these proteins themselves"}
        elif by != {"counted", "counted_in"}:
            return [*problems, f"{at}.ribosomal says how many ribosomes there are: `counted` with `counted_in`, or `drawn`: \"median\", as many as its own proteins at the middle"]
        if not (RIBOSOMAL_KEYS <= set(ribosomal) and whole(ribosomal["kinds"], 1) and whole(ribosomal["estimated"], 1) and ribosomal["estimated"] <= ribosomal["kinds"]
                and positive(ribosomal["copies"]) and positive(ribosomal["median"]) and isinstance(counted, list) and counted and all(whole(item, 1) for item in counted) and text(ribosomal["counted_in"]) and cites(ribosomal)):
            return [*problems, f"{at}.ribosomal takes all of {', '.join(sorted(RIBOSOMAL_KEYS))}: how many kinds, how many of them estimated, their copies together and the median; and the ribosomes counted, in what"]
        if "ribosomes" not in parts:
            problems.append(f"{at}.ribosomal is for a cell whose ribosomes are counted (cell.parts.ribosomes), which hold them")
    if not (whole(block["of"], 1) and whole(block["no_estimate"], 0) and len(rows) + ribosomal["estimated"] + block["no_estimate"] == block["of"]):
        problems.append(f"{at}: its rows ({len(rows)}), the ribosome's estimated kinds ({ribosomal['estimated']}) and those with no estimate ({block['no_estimate']}) are not the {block['of']} it is of")
    on = lambda *where: sum(row[1] for row in rows if row[4] in where)  # noqa: E731
    total, held = on(*sides) + ribosomal["copies"], on("in") if two else on("in", "outside")
    if positive(proteins.get("count")) and abs(total - proteins["count"]) > KINDS_WITHIN * proteins["count"]:
        problems.append(f"{at}: its copies come to {round(total)}, and the cell's count is {proteins['count']}")
    if abs(held - proteins.get("membrane", 0)) > KINDS_WITHIN * max(held, proteins.get("membrane", 0)):
        problems.append(f"{at}: its copies in or on the membrane come to {round(held)}, and the cell's are {proteins.get('membrane', 0)}")
    outer = on("outer", "on outer", "outside") if two else 0
    if abs(outer - proteins.get("outer", 0)) > KINDS_WITHIN * max(outer, proteins.get("outer", 0)):
        problems.append(f"{at}: its copies in, on or outside the outer membrane come to {round(outer)}, and the cell's are {proteins.get('outer', 0)}")
    problems += together_problems(block, f"{at}.together", text, cites)
    core = block.get("nucleoid")
    if core is not None and not (isinstance(core, dict) and set(core) == {"outside", "inside", "sources"} and cites(core) and parts.get("chromosome_kbp") and not parts.get("nucleus") and "ribosomal" in block and set(core["outside"]) <= {"ribosomes"}
                                 and set(core["inside"]) <= {item["id"] for item in block.get("together", [])}):
        problems.append(f"{at}.nucleoid says what keeps outside a free chromosome's region (ribosomes) and inside it (ids of together), with its sources")
    for item in block.get("compared", []):
        if not (isinstance(item, dict) and set(item) == COMPARED_KEYS and item["source"] in sources and text(item["who"]) and text(item["cells"]) and whole(item["proteins"], 1) and positive(item["median_fold"]) and positive(item["nine_in_ten_fold"]) and number(item["r"])):
            problems.append(f"{at}.compared is a list of other studies, each {', '.join(sorted(COMPARED_KEYS))}")
    grown = proteins.get("counted_in")
    if grown is not None and not (isinstance(grown, dict) and set(grown) == COUNTED_KEYS and all(isinstance(grown[key], str) and grown[key].strip() for key in ("strain", "medium", "when"))
                                  and all(positive(grown[key]) for key in ("volume_um3", "length_um", "across_um", "growth_per_hour")) and grown["length_um"] >= grown["across_um"] and grown["sources"] and all(key in sources for key in grown["sources"])):
        problems.append(f"cell.parts.proteins.counted_in is the cell the copies stand for: {', '.join(sorted(COUNTED_KEYS))}")
    totals = proteins.get("totals")
    if totals is not None and not (isinstance(totals, dict) and set(totals) == TOTALS_KEYS and totals["source"] in sources and all(isinstance(totals[key], int) and totals[key] > 0 for key in ("studies", "least", "most"))
                                   and totals["least"] < totals["most"] and totals["this"] in ("the most", "the least", "between")):
        problems.append(f"cell.parts.proteins.totals is what other studies count, as one source sets them side by side: {', '.join(sorted(TOTALS_KEYS))}; `this` is the most, the least or between")
    if not cites(block):
        problems.append(f"{at}.sources names keys of the species' sources")
    return problems


def turning_problems(item, at, sources):
    """What is wrong with a flagellum's forms and how they follow its motor (schema/SPECIES.md, "A flagellum's forms"): the
    five keys given together, on a flagellum alone; each form a hand, a helical radius or width and a pitch; the sense the
    species swims by, seen from the thread's far end, in one of its forms; the forms a reversed thread takes, in order; the
    times of a change, with what they rest on; and each with sources the species names."""
    given = [key for key in FLAGELLUM_TURNING if key in item]
    if not given:
        return []
    if item.get("kind") != "flagellum":
        return [f"{at} gives {', '.join(given)}, which only a flagellum takes"]
    if len(given) != len(FLAGELLUM_TURNING):
        return [f"{at} gives {', '.join(given)} without {', '.join(key for key in FLAGELLUM_TURNING if key not in item)}: a flagellum's forms and how they follow its motor are given together"]
    problems = []
    cites = lambda block: isinstance(block, dict) and isinstance(block.get("sources"), list) and block["sources"] and all(key in sources for key in block["sources"])  # noqa: E731
    hook = item["hook"]
    if not (isinstance(hook, dict) and set(hook) == {"length_nm", "sources"} and positive(hook.get("length_nm")) and cites(hook)):
        problems.append(f"{at}.hook is {{length_nm, sources}}: a length above zero, with sources the species names")
    forms, ids = item["forms"], []
    if not (isinstance(forms, list) and forms):
        problems.append(f"{at}.forms is a list of forms")
        forms = []
    for k, form in enumerate(forms):
        where = f"{at}.forms[{k}]"
        if not (isinstance(form, dict) and not set(form) - FORM_KEYS):
            problems.append(f"{where} takes {', '.join(sorted(FORM_KEYS))}")
            continue
        if not (isinstance(form.get("id"), str) and form["id"].strip() and isinstance(form.get("label"), str) and form["label"].strip()) or form["id"] in ids:
            problems.append(f"{where} has an id of its own and a label")
        ids.append(form.get("id"))
        if form.get("hand") not in ("left", "right"):
            problems.append(f"{where}.hand is left or right")
        if ("radius_um" in form) == ("across_um" in form) or not positive(form.get("radius_um", form.get("across_um"))):
            problems.append(f"{where} gives its helix's radius_um or its width across_um, one of them, above zero")
        if not positive(form.get("pitch_um")):
            problems.append(f"{where}.pitch_um is a length above zero")
        if not cites(form):
            problems.append(f"{where}.sources names keys of the species' sources")
    swims = item["swims"]
    if not (isinstance(swims, dict) and set(swims) == {"turning", "seen_from", "form", "sources"} and swims.get("turning") in ("counter-clockwise", "clockwise") and swims.get("seen_from") == "far end" and swims.get("form") in ids and cites(swims)):
        problems.append(f"{at}.swims is {{turning, seen_from, form, sources}}: counter-clockwise or clockwise, seen from the thread's far end, one of its forms, with sources")
    reversed_ = item["reversed"]
    if not (isinstance(reversed_, dict) and set(reversed_) == {"forms", "sources"} and isinstance(reversed_.get("forms"), list) and reversed_["forms"] and all(one in ids for one in reversed_["forms"]) and (not isinstance(swims, dict) or swims.get("form") not in reversed_["forms"]) and cites(reversed_)):
        problems.append(f"{at}.reversed is {{forms, sources}}: the forms a reversed thread takes, in order, none of them the one it swims by, with sources")
    changes = item["changes"]
    if not (isinstance(changes, dict) and set(changes) == CHANGE_KEYS and all(positive(changes.get(key)) for key in ("leave_s", "dwell_s", "join_s")) and changes.get("from") == "foot" and changes.get("basis") in ("measured", "assumed") and cites(changes)):
        problems.append(f"{at}.changes is {{leave_s, dwell_s, join_s, from, basis, sources}}: three times above zero, a change running from the foot, measured or a model's assumption, with sources")
    return problems


def left_out_sound(flag):
    """A species' own `left_out` on a capability (schema/SPECIES.md): since when, how the page names it, its short reason
    and what was decided, by whom and when, in plain words; nothing more."""
    keys = ("since", "says", "reason", "why")
    return isinstance(flag, dict) and set(flag) == set(keys) and all(isinstance(flag[key], str) and flag[key].strip() for key in keys) and bool(DAY.match(flag["since"]))


def point(value, length=3):
    return isinstance(value, list) and len(value) == length and all(number(item) for item in value)


class Reader:
    """Reads one folder of species files; collects warnings and remarks."""

    def __init__(self, folder, capabilities, left_out=(), parts=None):
        self.folder = Path(folder)
        self.capabilities = dict(capabilities)  # capability id -> the level it belongs to
        self.parts = dict(parts or {})  # capability id -> the map's part it is drawn at (the overlay's `part`), for the structures table
        # Capabilities the map leaves out of the picture for now: a species may still name a place
        # for one (its file keeps it for the day it returns); the scene does not carry that place.
        self.left_out = set(left_out)
        self.warnings = []
        self.remarks = []
        self.shapes = {}

    def warn(self, where, text):
        self.warnings.append(f"species {where}: {text}")

    def remark(self, where, text):
        self.remarks.append(f"species {where}: {text}")

    # ------------------------------------------------------------ shape files

    def outline(self, name, where):
        """A shape file, read once. Returns its parts' names and groups, or None."""
        if name in self.shapes:
            return self.shapes[name]["_names"] if self.shapes[name] else None
        self.shapes[name] = None
        path = self.folder / "shapes" / f"{name}.json"
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", name or ""):
            self.warn(where, f"the shape file's name {name!r} is not a plain file name")
            return None
        try:
            text = path.read_text(encoding="utf-8")
            data = json.loads(text)
        except (OSError, ValueError) as error:
            self.warn(where, f"the shape file shapes/{name}.json cannot be read ({type(error).__name__})")
            return None
        label = f"shapes/{name}.json"
        problems = []
        if PATHS.search(text):
            problems.append("it holds a machine path or a host name")
        if not isinstance(data, dict) or data.get("format") != SHAPE_FORMAT:
            problems.append(f"its format is not {SHAPE_FORMAT}")
            data = {}
        on = data.get("tissue_on")
        if on is not None and not (isinstance(on, dict) and point(on.get("at_um")) and number(on.get("clearance_um", 0))):
            problems.append("tissue_on needs at_um, a point, and may give clearance_um")
        names = set()
        parts = data.get("parts")
        if not isinstance(parts, list) or not parts:
            problems.append("it has no parts")
            parts = []
        for index, part in enumerate(parts):
            tag = part.get("name") if isinstance(part, dict) else None
            if not isinstance(part, dict) or not isinstance(tag, str) or not tag.strip():
                problems.append(f"part {index + 1} has no name")
                continue
            if part.get("kind") not in PART_KINDS:
                problems.append(f"part {tag!r} has the unknown kind {part.get('kind')!r}")
                continue
            names.add(tag)
            if isinstance(part.get("group"), str):
                names.add(part["group"])
            if part["kind"] == "loft":
                stations = part.get("stations")
                if not isinstance(stations, list) or len(stations) < 2 or not all(isinstance(s, list) and len(s) in (5, 6, 8) and all(number(v) for v in s) for s in stations):
                    problems.append(f"part {tag!r}: a loft needs two or more stations of 5, 6 or 8 numbers")
                rings = part.get("rings")
                if rings is not None and not (isinstance(rings, dict) and positive(rings.get("points")) and (positive(rings.get("step")) or positive(rings.get("every")))):
                    problems.append(f"part {tag!r}: rings needs points, and step or every")
                if part.get("lines") is not None and not (isinstance(part["lines"], list) and all(number(v) for v in part["lines"])):
                    problems.append(f"part {tag!r}: lines is a list of turns")
            elif part["kind"] == "lines":
                paths = part.get("paths")
                if not isinstance(paths, list) or not paths or not all(isinstance(p, dict) and isinstance(p.get("points"), list) and len(p["points"]) >= 2 and all(point(v) for v in p["points"]) for p in paths):
                    problems.append(f"part {tag!r}: lines needs paths, each with two or more points")
            else:
                if not (isinstance(part.get("at"), list) and part["at"] and all(point(v) for v in part["at"]) and positive(part.get("radius_um"))):
                    problems.append(f"part {tag!r}: discs needs at, a list of points, and radius_um")
            for key in ("strength", "edge", "fill", "alone"):
                if key in part and not (number(part[key]) and 0 <= part[key] <= 1):
                    problems.append(f"part {tag!r}: {key} runs from 0 to 1")
        if problems:
            for problem in problems[:4]:
                self.warn(label, problem)
            if len(problems) > 4:
                self.warn(label, f"and {len(problems) - 4} more of the kind")
            return None
        data["_names"] = names
        self.shapes[name] = data
        return names

    # ------------------------------------------------------------ one species

    def shape(self, level, shape, where):
        """Checks a level's shape. Returns the problems found."""
        problems = []
        if not isinstance(shape, dict) or not isinstance(shape.get("kind"), str):
            return [f"the {level} level needs a shape with a kind"]
        kind = shape["kind"]
        given = set(shape) - {"kind"}
        if level == "cell":
            if kind not in CELL_KINDS:
                return [f"the cell's shape has the unknown kind {kind!r}"]
            needed, optional = CELL_KINDS[kind]
            if needed - given:
                problems.append(f"a {kind} needs {', '.join(sorted(needed - given))}")
            if given - needed - optional:
                problems.append(f"a {kind} does not take {', '.join(sorted(given - needed - optional))}")
            for key in given & (needed | optional):
                if not positive(shape[key]):
                    problems.append(f"the cell's {key} must be a number above zero")
            if kind == "prism":
                if ("across_um" in shape) == ("radius_um" in shape):
                    problems.append("a prism takes across_um or radius_um, one of the two")
                if not (isinstance(shape.get("sides"), int) and 3 <= shape["sides"] <= 12):
                    problems.append("a prism has 3 to 12 sides")
            if kind == "capsule" and positive(shape.get("length_um")) and positive(shape.get("across_um")) and shape["length_um"] < shape["across_um"]:
                problems.append("a capsule is at least as long as it is across")
            if kind == "capsule" and positive(shape.get("tip_um")) and positive(shape.get("across_um")) and shape["tip_um"] > shape["across_um"]:
                problems.append("a capsule's tip is no wider than the capsule")
        elif level == "tissue":
            if kind != "cell sheet":
                return [f"the tissue's shape has the unknown kind {kind!r}"]
            if given - {"rings", "beyond"}:
                problems.append(f"a cell sheet does not take {', '.join(sorted(given - {'rings', 'beyond'}))}")
            if not (isinstance(shape.get("rings"), int) and 1 <= shape["rings"] <= 12):
                problems.append("a cell sheet has 1 to 12 rings")
            beyond = shape.get("beyond", [])
            if not (isinstance(beyond, list) and all(point(item, 2) for item in beyond)):
                problems.append("beyond is a list of [ring, strength]")
        else:
            if kind != "outline":
                return [f"the {level}'s shape has the unknown kind {kind!r}"]
            if given - {"ref", "parts", "context"}:
                problems.append(f"an outline does not take {', '.join(sorted(given - {'ref', 'parts', 'context'}))}")
            names = self.outline(shape.get("ref"), where)
            if names is None:
                problems.append(f"the {level}'s shape file could not be used")
            else:
                for key in ("parts", "context"):
                    listed = shape.get(key, [])
                    if not (isinstance(listed, list) and all(isinstance(item, str) for item in listed)):
                        problems.append(f"{key} is a list of part names")
                    else:
                        missing = [item for item in listed if item not in names]
                        if missing:
                            problems.append(f"the shape file has no part named {', '.join(missing)}")
        return problems

    def framing(self, level, entry):
        """Checks the optional framing of a level."""
        problems = []
        name = level
        if set(entry) - LEVEL_FIELDS:
            problems.append(f"the {name} level does not take {', '.join(sorted(set(entry) - LEVEL_FIELDS))}")
        if "label" in entry and not (isinstance(entry["label"], str) and entry["label"].strip()):
            problems.append(f"the {name} level's label is empty")
        if "note" in entry and not (isinstance(entry["note"], str) and entry["note"].strip()):
            problems.append(f"the {name} level's note is empty")
        notes = entry.get("notes", [])
        if not isinstance(notes, list):
            problems.append(f"the {name} level's notes is a list")
            notes = []
        for item in notes:
            if isinstance(item, str) and item.strip():
                continue
            if not (isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip()) or ("at_um" in item and not point(item["at_um"])) or set(item) - {"text", "short", "at_um", "lift", "roomy"}:
                problems.append(f"a note of the {name} level needs text, and may give short, at_um, lift and roomy")
        for key in ("centre_um", "label_um"):
            if key in entry and not point(entry[key]):
                problems.append(f"the {name} level's {key} is a point")
        view = entry.get("view")
        if view is not None and not (isinstance(view, dict) and not set(view) - {"frame_um", "toward_um", "azimuth", "polar"} and ("frame_um" not in view or (point(view["frame_um"], 2) and all(positive(v) for v in view["frame_um"]))) and ("toward_um" not in view or point(view["toward_um"])) and all(number(view.get(key, 0)) for key in ("azimuth", "polar"))):
            problems.append(f"the {name} level's view takes frame_um, toward_um, azimuth and polar")
        for key in ("fade_in_um", "fade_out_um"):
            if key in entry and not (point(entry[key], 2) and 0 < entry[key][0] < entry[key][1]):
                problems.append(f"the {name} level's {key} is two rising distances")
        kept = entry.get("kept")
        if kept is not None and not (level == "cell" and isinstance(kept, dict) and set(kept) == {"celsius"} and number(kept["celsius"]) and 0 <= kept["celsius"] <= 100):
            problems.append("kept is of the cell level, and gives celsius, from 0 to 100")
        mark = entry.get("sheet_mark")
        if mark is not None and not (isinstance(mark, dict) and not set(mark) - {"band", "note", "note_at_um", "roomy"} and positive(mark.get("band", 0.02)) and ("note_at_um" not in mark or point(mark["note_at_um"]))):
            problems.append(f"the {name} level's sheet_mark takes band, note, note_at_um and roomy")
        return problems

    def species(self, path, given=None, at=None, stages=True):
        """One species file as the scene carries it, or None with one warning. `given` is a species already parsed, checked
        as if it were the file at `path` and named `at`; `stages` False for one read through a stage (schema/SPECIES_STAGES.md)."""
        where = at or path.name
        try:
            text = path.read_text(encoding="utf-8") if given is None else json.dumps(given, ensure_ascii=False)
            data = json.loads(text)
        except (OSError, ValueError) as error:
            self.warn(where, f"it cannot be read ({type(error).__name__}); it is left out")
            return None
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            self.warn(where, f"its format is not {FORMAT}; it is left out")
            return None
        problems = []
        if data.get("id") != path.stem:
            problems.append(f"its id {data.get('id')!r} is not the file's name")
        if PATHS.search(text):
            problems.append("it holds a machine path or a host name")
        for key in ("label", "organism", "plain"):
            if not (isinstance(data.get(key), str) and data[key].strip()):
                problems.append(f"it has no {key}")
        if not number(data.get("order")):
            problems.append("order is a number")
        # The heading the species stands under in the list of species; a few words, or not given.
        if data.get("group") is not None and not (isinstance(data["group"], str) and data["group"].strip() and len(data["group"]) <= 40):
            problems.append("group is a heading of a few words")
        if not isinstance(data.get("default", False), bool):
            problems.append("default is true or false")
        if not (isinstance(data.get("made"), str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", data["made"])):
            problems.append("made is a day, as 2026-11-14")
        if data.get("taxon") is not None and not isinstance(data["taxon"], int):
            problems.append("taxon is a whole number")
        modelled = data.get("modelled")
        if not (isinstance(modelled, dict) and modelled.get("state") in STATES and isinstance(modelled.get("text"), str) and modelled["text"].strip()):
            problems.append(f"modelled needs a state ({', '.join(STATES)}) and a text")
        sources = data.get("sources", {})
        if not isinstance(sources, dict):
            problems.append("sources is keyed")
            sources = {}
        for key, source in sources.items():
            if not (isinstance(source, dict) and isinstance(source.get("text"), str) and source["text"].strip() and (source.get("doi") or source.get("url")) and source.get("accessed")):
                problems.append(f"the source {key!r} needs a text, a doi or a url, and the day it was read")
            elif source.get("url") and not str(source["url"]).startswith("https://"):
                problems.append(f"the source {key!r} gives an address that is not https")

        # The levels, small to large.
        levels = data.get("levels")
        if not isinstance(levels, list) or not all(isinstance(entry, dict) for entry in levels):
            problems.append("levels is a list")
            levels = []
        ids = [entry.get("id") for entry in levels]
        if any(level not in LEVELS for level in ids):
            problems.append(f"a level's id is one of {', '.join(LEVELS)}")
        elif ids != sorted(set(ids), key=LEVELS.index):
            problems.append("the levels run from small to large, each once")
        for needed in ("molecules", "cell"):
            if needed not in ids:
                problems.append(f"it has no {needed} level")
        further = data.get("no_further_levels")
        if any(level not in ids for level in FURTHER) and not (isinstance(further, str) and further.strip()):
            problems.append("a species without tissue, organ or organism says so in no_further_levels")
        for entry in levels:
            level = entry.get("id")
            if level not in LEVELS:
                continue
            problems += self.framing(level, entry)
            if level != "molecules":
                problems += self.shape(level, entry.get("shape"), where)
            elif "shape" in entry:
                problems.append("the molecules level takes no shape")
            for key in entry.get("sources", []) if isinstance(entry.get("sources", []), list) else []:
                if key not in sources:
                    problems.append(f"the {level} level cites {key!r}, which is not among the sources")

        # The cell: what it holds, and which capabilities have a place in it.
        cell = data.get("cell")
        if not isinstance(cell, dict):
            problems.append("it has no cell")
            cell = {}
        parts = cell.get("parts", {})
        if not isinstance(parts, dict):
            problems.append("cell.parts is keyed")
            parts = {}
        if set(parts) - PARTS:
            problems.append(f"the viewer cannot draw the part {', '.join(sorted(set(parts) - PARTS))}")
        if "membranes" in parts and parts["membranes"] not in (1, 2):
            problems.append("a cell has 1 or 2 membranes")
        for key in ("wall", "nucleus"):
            if key in parts and not isinstance(parts[key], bool):
                problems.append(f"cell.parts.{key} is true or false")
        organelles = parts.get("organelles")
        if organelles is not None and not (isinstance(organelles, list) and all(item in ORGANELLES for item in organelles)):
            problems.append(f"organelles is a list from {', '.join(ORGANELLES)}")
            organelles = None
        for key in ("chromosome_kbp", "ribosomes"):
            if key in parts and not positive(parts[key]):
                problems.append(f"cell.parts.{key} is a number above zero")
        if parts.get("nucleus") and "chromosome_kbp" in parts:
            problems.append("a free chromosome is drawn only in a cell without a nucleus")
        # Appendages: each a kind the viewer can draw, with its count and sizes (a number or a
        # range of two), where it stands, the membrane it starts at, and the sources of its numbers.
        appendages = parts.get("appendages", [])
        if not isinstance(appendages, list):
            problems.append("cell.parts.appendages is a list")
            appendages = []
        amount = lambda value: positive(value) or (isinstance(value, list) and len(value) == 2 and all(positive(item) for item in value) and value[0] <= value[1])
        for index, item in enumerate(appendages):
            at = f"cell.parts.appendages[{index}]"
            if not isinstance(item, dict):
                problems.append(f"{at} is keyed")
                continue
            if set(item) - APPENDAGE_KEYS:
                problems.append(f"{at} has a key the contract does not give: {', '.join(sorted(set(item) - APPENDAGE_KEYS))}")
            if item.get("kind") not in APPENDAGE_KINDS:
                problems.append(f"{at}.kind is one of {', '.join(APPENDAGE_KINDS)}")
            if not (isinstance(item.get("label"), str) and item["label"].strip()):
                problems.append(f"{at} has no label")
            for key in ("count", "length_um", "width_nm"):
                if not amount(item.get(key)):
                    problems.append(f"{at}.{key} is a number above zero, or a range of two")
            if item.get("where") not in APPENDAGE_WHERE:
                problems.append(f"{at}.where is one of {', '.join(APPENDAGE_WHERE)}")
            if item.get("from") not in APPENDAGE_FROM:
                problems.append(f"{at}.from is one of {', '.join(APPENDAGE_FROM)}")
            if (item.get("from") == "cell membrane") != (parts.get("membranes", 1) == 1):
                problems.append(f"{at}.from names a membrane the cell does not have")
            cited = item.get("sources")
            if not (isinstance(cited, list) and cited and all(key in sources for key in cited)):
                problems.append(f"{at}.sources names keys of the species' sources")
            base = item.get("base")
            if base is not None and not (isinstance(base, dict) and set(base) == {"id", "label", "mark", "value"} and all(isinstance(value, str) and value.strip() for value in base.values())):
                problems.append(f"{at}.base gives an id, a label, and the mark and value of its proteins")
            problems.extend(turning_problems(item, at, sources))
        held = set(ANIMAL_ORGANELLES if organelles is None and parts.get("nucleus") else organelles or [])
        # A wall's thickness, and the size and number of the organelles the cell holds: each a number or a range of two.
        if "wall_nm" in parts:
            if not amount(parts["wall_nm"]):
                problems.append("cell.parts.wall_nm is a number above zero, or a range of two")
            if not parts.get("wall"):
                problems.append("a wall's thickness is given only for a cell with a wall")
        # The envelope's widths, for a cell to scale: each a number above zero, with its source and where the number stands.
        envelope = parts.get("envelope")
        if envelope is not None:
            if not isinstance(envelope, dict) or set(envelope) - ENVELOPE_KEYS:
                problems.append(f"cell.parts.envelope takes {', '.join(sorted(ENVELOPE_KEYS))}")
                envelope = {}
            for key in ENVELOPE_KEYS - {"sources", "read"}:
                if key in envelope and not amount(envelope[key]):
                    problems.append(f"cell.parts.envelope.{key} is a number above zero, or a range of two")
            if not set(envelope) & (ENVELOPE_KEYS - {"sources", "read"}):
                problems.append("cell.parts.envelope gives no number")
            if any(key in envelope for key in ("wall_nm", "wall_to_outer_nm")) and not parts.get("wall"):
                problems.append("cell.parts.envelope gives a wall to a cell without one")
            if any(key in envelope for key in ("outer_nm", "between_nm", "wall_to_outer_nm")) and parts.get("membranes", 1) != 2:
                problems.append("cell.parts.envelope gives an outer membrane to a cell with one membrane")
            cited = envelope.get("sources")
            if not (isinstance(cited, list) and cited and all(key in sources for key in cited)):
                problems.append("cell.parts.envelope.sources names keys of the species' sources")
            read = envelope.get("read")
            if read is not None and not (isinstance(read, dict) and read.get("source") in (cited or []) and isinstance(read.get("where"), str) and read["where"].strip()):
                problems.append("cell.parts.envelope.read names one of its sources and where in it the numbers stand")
        # How many protein molecules the cell holds, and how many of them in its membrane: for the crowd drawn to scale.
        proteins = parts.get("proteins")
        if proteins is not None:
            if not isinstance(proteins, dict) or set(proteins) - PROTEIN_KEYS or not positive(proteins.get("count")):
                problems.append(f"cell.parts.proteins takes {', '.join(sorted(PROTEIN_KEYS))}, with a count above zero")
                proteins = {}
            if "membrane" in proteins and not (positive(proteins["membrane"]) and proteins["membrane"] <= proteins.get("count", 0)):
                problems.append("cell.parts.proteins.membrane is a number above zero, no more than the count")
            cited = proteins.get("sources")
            if not (isinstance(cited, list) and cited and all(key in sources for key in cited)):
                problems.append("cell.parts.proteins.sources names keys of the species' sources")
            if "kinds" in proteins:
                problems.extend(kinds_problems(proteins["kinds"], proteins, parts, sources))
        ribosome = parts.get("ribosome")
        if ribosome is not None:
            problems.extend(ribosome_problems(ribosome, sources))
        sizes = parts.get("organelle_sizes", {})
        if not isinstance(sizes, dict):
            problems.append("cell.parts.organelle_sizes is keyed by organelle")
            sizes = {}
        for word, item in sizes.items():
            at = f"cell.parts.organelle_sizes.{word}"
            if word not in held:
                problems.append(f"{at}: the cell does not hold this organelle")
            if not isinstance(item, dict) or set(item) - ORGANELLE_SIZE_KEYS:
                problems.append(f"{at} takes {', '.join(sorted(ORGANELLE_SIZE_KEYS))}")
                continue
            for key in ("count", "volume_fl", "across_um"):
                if key in item and not amount(item[key]):
                    problems.append(f"{at}.{key} is a number above zero, or a range of two")
            share = item.get("share")
            if share is not None and not all(isinstance(value, (int, float)) and not isinstance(value, bool) and 0 < value <= 1 for value in (share if isinstance(share, list) and len(share) == 2 else [share])):
                problems.append(f"{at}.share is a part of the cell's volume, above 0 and at most 1, or a range of two")
            if not set(item) & {"count", "volume_fl", "across_um", "share"}:
                problems.append(f"{at} gives no number")
            cited = item.get("sources")
            if not (isinstance(cited, list) and cited and all(key in sources for key in cited)):
                problems.append(f"{at}.sources names keys of the species' sources")
        capabilities = cell.get("capabilities", {})
        if not isinstance(capabilities, dict):
            problems.append("cell.capabilities is keyed")
            capabilities = {}
        for key, entry in capabilities.items():
            if key not in self.capabilities:
                problems.append(f"{key} is not a capability of the map")
            elif not (isinstance(entry, dict) and entry.get("place") in PLACES):
                problems.append(f"{key} needs a place, absent or present")
            elif entry["place"] == "absent" and not (isinstance(entry.get("why"), str) and entry["why"].strip()):
                problems.append(f"{key} is absent without a why")
            elif set(entry) - {"place", "why", "note", "left_out"}:
                problems.append(f"{key} takes place, why, note and left_out")
            elif "left_out" in entry and (entry["place"] != "present" or not left_out_sound(entry["left_out"])):
                problems.append(f"{key}.left_out is for a capability that is present: since (a date), says, reason and why, each a text, and nothing more")
        facts = cell.get("facts", [])
        if not isinstance(facts, list):
            problems.append("cell.facts is a list")
            facts = []
        for fact in facts:
            if not (isinstance(fact, dict) and isinstance(fact.get("label"), str) and isinstance(fact.get("value"), str) and isinstance(fact.get("sources", []), list)):
                problems.append("a fact needs a label, a value and the keys of its sources")
            else:
                for key in fact.get("sources", []):
                    if key not in sources:
                        problems.append(f"the fact {fact['label']!r} cites {key!r}, which is not among the sources")
        if set(cell) - {"facts", "parts", "capabilities"}:
            problems.append(f"cell does not take {', '.join(sorted(set(cell) - {'facts', 'parts', 'capabilities'}))}")
        # The species' own cell type (schema/ENTRIES.md, CELL_TYPES.md): {id, label, loop}, `loop` the id of its looping run
        # among the packaged replays. The entries reader (tools/lib/entries.py) gives the species its cell types from it;
        # until the scene is read through that reader, the block is carried as it is, so that the Cell view finds the run.
        own_type = data.get("cell_type")
        if own_type is not None and not (
            isinstance(own_type, dict) and not set(own_type) - {"id", "label", "loop"}
            and all(isinstance(own_type[key], str) and own_type[key].strip() for key in own_type)
        ):
            problems.append("cell_type is {id, label, loop}, each a text that is not empty")

        if problems:
            self.warn(where, problems[0] if len(problems) == 1 else f"{problems[0]} (and {len(problems) - 1} more: {'; '.join(problems[1:4])})")
            return None

        # Within the contracts' letter, but worth a look.
        absent = {key for key, entry in capabilities.items() if entry["place"] == "absent"}
        for key, part in sorted(self.parts.items()):
            if key in self.capabilities and key not in absent and holds_structure(parts, part) is False:
                self.remark(where, f"{key} is present, but the cell holds no {STRUCTURES['structures'][part]['names']}: it cannot be drawn")
        tissue = "tissue" in ids
        for key, level in self.capabilities.items():
            if level == "tissue" and not tissue and key not in capabilities:
                self.remark(where, f"{key} belongs to a tissue, which this species does not have; it is listed with no_further_levels as its reason")
        out = {key: data[key] for key in ("id", "label", "organism", "taxon", "plain", "group", "order", "made", "modelled") if key in data}
        out["default"] = bool(data.get("default", False))
        out["levels"] = levels
        if further:
            out["no_further_levels"] = further
        # A capability this species keeps out of its own picture for now (its `left_out`): carried into the scene with
        # the flag, which the Cell view reads; the place and its note stay, so removing the flag draws it again.
        for key, entry in sorted(capabilities.items()):
            if "left_out" in entry and key not in self.left_out:
                self.remark(where, f"its place for {key} is left out of its picture since {entry['left_out']['since']}: {entry['left_out']['reason']}")
        waiting = sorted(key for key in capabilities if key in self.left_out)
        if waiting:
            self.remark(where, f"its place for {', '.join(waiting)} is not shown: left out of the picture for now")
            capabilities = {key: entry for key, entry in capabilities.items() if key not in self.left_out}
        out["cell"] = {"facts": facts, "parts": parts, "capabilities": capabilities}
        if own_type is not None:
            out["cell_type"] = {key: value.strip() for key, value in own_type.items()}
        out["sources"] = sources
        # Its life stages (schema/SPECIES_STAGES.md), read where the page reads them: carried whole where the block and the
        # species read through each of its drawn stages are sound, else left out with a warning, the species as before.
        if stages and "stages" in data:
            block = self.stages(path, data, where)
            if block is not None:
                out["stages"] = block
        return out

    def stages(self, path, data, where):
        """The species' stages block, held to its contract by the page's own reader (src/scene/life_stages.js, through
        node), and every species read through one of its drawn stages held to this file's contract; None with a warning."""
        read = read_stages(data)
        if read.get("error"):
            self.warn(where, f"its stages cannot be read: {read['error']}; the species is shown without them")
            return None
        if read["problems"]:
            first = read["problems"][0]
            more = f" (and {len(read['problems']) - 1} more: {'; '.join(item['code'] for item in read['problems'][1:4])})" if len(read["problems"]) > 1 else ""
            self.warn(where, f"its stages are refused, {first['code']}: {first['says']}{more}; the species is shown without them")
            return None
        warned = len(self.warnings)
        for stage in read["drawn"]:
            self.species(path, given=stage["species"], at=f"{where} at its stage {stage['id']}", stages=False)
        if len(self.warnings) > warned:
            self.warn(where, "a species read through one of its stages breaks the species contract (above); the species is shown without its stages")
            return None
        return data["stages"]

    def run(self):
        found = []
        if self.folder.is_dir():
            for path in sorted(self.folder.glob("*.json")):
                species = self.species(path)
                if species:
                    found.append(species)
        found.sort(key=lambda item: (item["order"], item["id"]))
        defaults = [item["id"] for item in found if item["default"]]
        if found and len(defaults) != 1:
            self.warn("files", f"exactly one species is the default; {len(defaults)} say so" + (f" ({', '.join(defaults)})" if defaults else ""))
            for item in found:
                item["default"] = item["id"] == (defaults[0] if defaults else found[0]["id"])
        # The outlines its levels name, and those its life stages' levels name (schema/SPECIES_STAGES.md).
        levels = lambda item: [*item["levels"], *(level for stage in item.get("stages", {}).get("list", []) for level in stage.get("levels", []))]  # noqa: E731
        used = {entry["shape"]["ref"] for item in found for entry in levels(item) if isinstance(entry.get("shape"), dict) and entry["shape"].get("kind") == "outline"}
        shapes = {name: {key: value for key, value in data.items() if key != "_names"} for name, data in self.shapes.items() if data and name in used}
        return found, shapes


# The page's own reader of a species' life stages: the build asks it, so that the block and the species read through a
# stage are worked out once (schema/SPECIES_STAGES.md). It needs node; where node is missing or the reader throws, the
# warning says what failed, and for which species and stage.
LIFE_STAGES = Path(__file__).resolve().parents[2] / "src" / "scene" / "life_stages.js"
STAGES_SCRIPT = """
import { readFileSync } from "node:fs";
const { readStages, speciesAt } = await import(process.argv[1]);
const species = JSON.parse(readFileSync(0, "utf8"));
const read = readStages(species);
const out = { problems: read && !read.ok ? read.problems : [], drawn: [] };
if (read?.ok) {
  for (const stage of read.stages) {
    if (stage.own || stage.missing !== undefined) continue;
    let composed;
    try {
      composed = speciesAt(species, stage.id);
    } catch (error) {
      throw new Error(`the reader failed at the stage ${stage.id}: ${error.message}`);
    }
    const { stages, stage: _at, ...file } = composed;
    out.drawn.push({ id: stage.id, species: file });
  }
}
process.stdout.write(JSON.stringify(out));
"""


def read_stages(data):
    """{problems, drawn: [{id, species}]} from the page's reader, or {error} saying what failed."""
    try:
        done = subprocess.run(["node", "--input-type=module", "-e", STAGES_SCRIPT, LIFE_STAGES.as_uri()], input=json.dumps(data), capture_output=True, text=True, timeout=60, check=False)
    except FileNotFoundError:
        return {"error": "node is not on this machine, and the build reads stages through src/scene/life_stages.js"}
    except subprocess.TimeoutExpired:
        return {"error": "the page's reader (src/scene/life_stages.js, through node) did not answer within a minute"}
    if done.returncode != 0:
        lines = [line for line in done.stderr.splitlines() if line.strip()]
        said = next((line for line in lines if line.startswith("Error")), lines[-1] if lines else f"node ended with {done.returncode}")
        return {"error": f"the page's reader (src/scene/life_stages.js, through node) failed: {said.strip()[:300]}"}
    try:
        return json.loads(done.stdout)
    except ValueError:
        return {"error": "the page's reader (src/scene/life_stages.js, through node) gave no answer it could be read by"}


def read_species(folder, capabilities, left_out=(), parts=None):
    """(species, shapes, warnings, remarks) for the folder; all empty where it does not exist.

    `left_out` names the capabilities the map leaves out of the picture for now: a species' place
    for one is read and checked like any other, and left out of what is returned, with a remark.
    `parts` maps a capability to the map's part it is drawn at (the overlay's `part`): where it is
    drawn at a structure the cell does not hold (data/parts/structures.json), the build remarks on it.
    """
    reader = Reader(folder, capabilities, left_out, parts)
    species, shapes = reader.run()
    return species, shapes, reader.warnings, reader.remarks
