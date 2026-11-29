"""The strings note, the engine constants note and the format-sample notes (TABLE.md sections 6 and 7,
CRITERIA.md sections 4 and 11)."""

import glob
import math
import os
import re

from . import jsonio
from . import laws
from .dec import is_number

STRINGS_KIND = "rotary-load registered strings, version 1"
CONSTANTS_KIND = "rotary-load engine constants, version 1"

# TABLE.md section 6: the thirteen ledgers, a floor, with their units.
FLOOR_LEDGERS = {
    "local": "fmol", "outside": "fmol", "total": "fmol",
    "charge": "C", "electrode": "C", "global_charge": "C",
    "energy": "pJ", "reservoir_work": "pJ", "electrode_work": "pJ", "metabolic_work": "pJ",
    "rotor_energy": "pJ", "rotor_turns": "rad", "dissipation": "pJ",
}
ROLES = ("rotor_energy", "rotor_turns", "energy", "material")
# Where the note's roles are unavailable (absent or refused note): the roles' engine names as TABLE.md
# section 6 states them (the material role is the engine's `local`).
DEFAULT_ROLES = {"rotor_energy": "rotor_energy", "rotor_turns": "rotor_turns", "energy": "energy",
                 "material": "local"}
IDS_KEYS = ("model", "inner_model", "solver", "kind", "law", "x2", "register_model", "register_reaction")
RUN_IDS_KEYS = ("model", "solver", "kinds", "laws", "operators")
STRINGS_TOP = ("kind", "revision", "ids", "runs", "ledgers", "roles", "constants_note", "constants_sha256")
_CONST_NOTE_NAME = re.compile(r"^ENGINE-CONSTANTS-\d{4}-\d{2}-\d{2}\.json$")


class StringsNote:
    """valid: the note is present and not refused. present: a file was found. Refused notes still lend their
    ledgers (with the floor's) to M1's form, the strict side for an honest run's stop."""

    def __init__(self):
        self.path = None
        self.present = False
        self.valid = False
        self.refusals = []
        self.flags = []
        self.revision = None
        self.ids = {}
        self.runs = {}
        self.ledgers = {}
        self.ledger_units = {}  # name -> set of admitted units (one when valid)
        self.roles = dict(DEFAULT_ROLES)
        self.constants_note = None
        self.constants_sha256 = None
        self.sha256 = None

    def role_ledger(self, role):
        return self.roles.get(role, DEFAULT_ROLES.get(role))

    def run_ids(self, run, registry):
        """The note's entry for a run; a retry run's entry is its world's (TABLE.md section 6): the note's
        own entry under the retry's name where it has one, else the entry of the world's judged run at the
        finest step (arm 4) or its judged run (arm 6)."""
        if run.name in self.runs:
            return self.runs[run.name]
        if run.is_retry:
            cands = [r for r in registry.judged_runs_of_world(run.world) if r.variant is None]
            cands.sort(key=lambda r: (r.h if r.h is not None else 0))
            for r in cands:
                if r.name in self.runs:
                    return self.runs[r.name]
        return None


def _is_str_list(v):
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


def read_strings_note(path, structure_only=False):
    note = StringsNote()
    note.path = path
    if path is None or not os.path.exists(path):
        note.refusals.append("absent")
        note.ledger_units = {k: {v} for k, v in FLOOR_LEDGERS.items()}
        return note
    note.present = True
    raw, res = jsonio.parse_file(path)
    note.sha256 = jsonio.sha256_bytes(raw)
    if not res.ok:
        note.refusals.append("does not parse: " + res.error)
        note.ledger_units = {k: {v} for k, v in FLOOR_LEDGERS.items()}
        return note
    if res.has_dups:
        note.refusals.append("a key repeated")
    # Every occurrence's ledgers are read (with the floor's) for M1's form; the first occurrence for the rest.
    units = {k: {v} for k, v in FLOOR_LEDGERS.items()}
    for var in jsonio.variants(res.obj, limit=16):
        led = var.get("ledgers") if isinstance(var, dict) else None
        if isinstance(led, dict):
            for k, v in led.items():
                if isinstance(v, str):
                    units.setdefault(k, set()).add(v)
    doc = jsonio.plain(res.obj)
    _check_strings_layout(note, doc, structure_only)
    if note.refusals:
        note.ledger_units = units
    else:
        note.valid = True
        note.ledger_units = {k: {v} for k, v in note.ledgers.items()}
    return note


def _check_strings_layout(note, doc, structure_only):
    bad = note.refusals
    if not isinstance(doc, dict):
        bad.append("not an object")
        return
    keys = set(doc)
    for k in STRINGS_TOP:
        if k not in keys:
            bad.append("lacks key %s" % k)
    for k in sorted(keys - set(STRINGS_TOP)):
        bad.append("departs from the layout: key %s" % k)
    if doc.get("kind") != STRINGS_KIND:
        bad.append("kind departs")
    rev = doc.get("revision")
    if not (isinstance(rev, str) and (structure_only or jsonio.HEX40.match(rev))):
        bad.append("revision is not 40 lowercase hex digits")
    else:
        note.revision = rev
    ids = doc.get("ids")
    if not isinstance(ids, dict) or set(ids) != set(IDS_KEYS) or not all(isinstance(v, str) for v in ids.values()):
        bad.append("ids departs from the layout")
    else:
        note.ids = ids
    runs = doc.get("runs")
    if not isinstance(runs, dict):
        bad.append("runs is not an object")
    else:
        for name, ent in runs.items():
            if not (isinstance(ent, dict) and set(ent) == set(RUN_IDS_KEYS) and isinstance(ent["model"], str)
                    and isinstance(ent["solver"], str) and _is_str_list(ent["kinds"])
                    and _is_str_list(ent["laws"]) and _is_str_list(ent["operators"])):
                bad.append("runs[%s] departs from the layout" % name)
        note.runs = {k: v for k, v in runs.items() if isinstance(v, dict)}
    led = doc.get("ledgers")
    if not isinstance(led, dict) or not all(isinstance(v, str) for v in led.values()):
        bad.append("ledgers departs from the layout")
    else:
        note.ledgers = led
        for name, unit in FLOOR_LEDGERS.items():
            if name not in led:
                bad.append("lacks the ledger %s" % name)
            elif led[name] != unit and not structure_only:
                # TABLE.md section 6 fixes the floor's units; a departing unit departs from the layout.
                bad.append("ledger %s in %s, not %s" % (name, led[name], unit))
    roles = doc.get("roles")
    if not isinstance(roles, dict) or set(roles) != set(ROLES) or not all(isinstance(v, str) for v in roles.values()):
        bad.append("roles departs from the layout")
    else:
        for r, v in roles.items():
            if isinstance(led, dict) and v not in led:
                bad.append("role %s names %s, not a ledger of the note" % (r, v))
        if roles.get("material") != "local" and not structure_only:
            bad.append("the material role is %s, not the engine's local (TABLE.md section 6)" % roles.get("material"))
        note.roles = dict(roles)
    cn = doc.get("constants_note")
    if not (isinstance(cn, str) and (structure_only or _CONST_NOTE_NAME.match(cn))):
        bad.append("constants_note departs from the layout")
    else:
        note.constants_note = cn
    cs = doc.get("constants_sha256")
    if not (isinstance(cs, str) and (structure_only or jsonio.HEX64.match(cs))):
        bad.append("constants_sha256 is not 64 lowercase hex digits")
    else:
        note.constants_sha256 = cs


class ConstantsResult:
    def __init__(self):
        self.path = None
        self.valid = False
        self.refusals = []
        self.constants = laws.CEILINGS
        self.values = None


CONST_KEYS = ("kind", "build_revision", "bracket_halvings", "c_forward", "c_reverse", "argument_bound")


def read_constants_note(spec_dir, strings):
    """CRITERIA.md section 11. A note missing, with a duplicate key, outside a ceiling, departing from the
    layout, or whose sha256 departs from the strings note's is refused: every entry is formed at the ceilings."""
    out = ConstantsResult()
    name = strings.constants_note if strings is not None else None
    if not name:
        out.refusals.append("no note named (the strings note is absent or names none)")
        return out
    path = os.path.join(spec_dir, name)
    out.path = path
    if not os.path.exists(path):
        out.refusals.append("missing: %s" % name)
        return out
    raw, res = jsonio.parse_file(path)
    sha = jsonio.sha256_bytes(raw)
    if strings.constants_sha256 is None or sha != strings.constants_sha256:
        out.refusals.append("sha256 departs from the strings note's constants_sha256")
    if not res.ok:
        out.refusals.append("does not parse: " + res.error)
        return out
    if res.has_dups:
        # Reading 4, item 5: a note with a duplicate key is refused, by name.
        out.refusals.append("a duplicate key: %s" % ", ".join(sorted(set(jsonio.dup_keys(res.obj)))))
    doc = jsonio.plain(res.obj)
    if not isinstance(doc, dict) or set(doc) != set(CONST_KEYS):
        out.refusals.append("departs from the layout (keys)")
        return out
    if doc["kind"] != CONSTANTS_KIND:
        out.refusals.append("kind departs")
    if not (isinstance(doc["build_revision"], str) and jsonio.HEX40.match(doc["build_revision"])):
        out.refusals.append("build_revision is not 40 lowercase hex digits")
    L = doc["bracket_halvings"]
    if not (isinstance(L, int) and not isinstance(L, bool)):
        out.refusals.append("bracket_halvings is not an integer")
    elif L < laws.CEILING_L_BR:
        out.refusals.append("bracket_halvings below its ceiling of 52")
    for k in ("c_forward", "c_reverse"):
        v = doc[k]
        if not (is_number(v) and math.isfinite(float(v))):
            out.refusals.append("%s is not a finite number" % k)
        elif not (0 <= v <= laws.CEILING_C):
            out.refusals.append("%s outside [0, 1024]" % k)
    a = doc["argument_bound"]
    if not (is_number(a) and math.isfinite(float(a)) and a >= 0):
        out.refusals.append("argument_bound is not a finite non-negative number")
    out.values = doc
    if not out.refusals:
        out.valid = True
        out.constants = laws.Constants(L, doc["c_forward"], doc["c_reverse"], a_max=doc["argument_bound"],
                                       filed=True, note=name)
    return out


NOTE_PATTERNS = ("FORMAT-SAMPLE-SHA256SUMS-*", "FORMAT-SAMPLE-REGENERATED-SHA256SUMS-*")


class NoteRefused(Exception):
    """A format-sample note with a line outside SHA256SUMS' text form. A note is the lead's: a malformed one stops
    the judgement before any table is read, rather than weaken a refusal (the lead's strict guard, 29 November)."""

    def __init__(self, problems):
        Exception.__init__(self, "; ".join("%s line %d: %s" % p for p in problems))
        self.problems = problems  # [(file name, line number, reason)]


def format_sample_notes(spec_dir):
    """The lead's format-sample notes (TABLE.md section 7): every file directly in the spec folder named
    FORMAT-SAMPLE-SHA256SUMS-* or FORMAT-SAMPLE-REGENERATED-SHA256SUMS-*. Every line of each must be
    `<64 lowercase hex>  <path>` (sha256sum's text form); any other line, a blank one among them, raises
    NoteRefused naming the file and the line. Returns ([(file name, lines)], the union of the sha256s)."""
    paths = []
    for pat in NOTE_PATTERNS:
        paths.extend(sorted(glob.glob(os.path.join(spec_dir, pat))))
    shas, read, problems = set(), [], []
    for p in paths:
        name = os.path.basename(p)
        with open(p, "rb") as fh:
            raw = fh.read()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            problems.append((name, 0, "not utf-8"))
            continue
        lines = text.splitlines()
        for i, line in enumerate(lines, 1):
            m = jsonio.SUMS_LINE.match(line)
            if not m:
                problems.append((name, i, "not a line of the form <64 lowercase hex>  <path>"))
                continue
            shas.add(m.group(1))
        read.append((name, len(lines)))
    if problems:
        raise NoteRefused(problems)
    return read, shas


def format_sample_hashes(spec_dir):
    """Every sha256 listed in the lead's format-sample notes; raises NoteRefused on a malformed line."""
    return format_sample_notes(spec_dir)[1]
