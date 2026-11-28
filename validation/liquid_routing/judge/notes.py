"""The files outside the spec folder that the judge reads or writes (README's list; amendment 5, L1 to L3).

- the strings note (L3), the lead's: ``registered_strings.json`` and its phase-2 and rehearsal counterparts;
- ``takeover_map.json`` (L1, version 2), the builder's, and ``takeover_map_rehearsal.json``;
- ``retry_owed.json`` (L2), the judge's own;
- the lead's two notes of the format sample's sha256s (TABLE.md §4; amendment 7, item 9);
- the lead's phase-2 note, ``phase2_not_judged.json`` (amendment 5 V4; amendment 7, item 11).

A strings note or a map that is refused, for a duplicate key (amendment 7, item 2) or any other fault, refuses every
run or pair it binds, and their readouts and digests are still judged, a fail standing. A repeated key's
occurrences are each judged (``set_choices``), as a table's are.
"""

import hashlib
import os
import re

from . import sjson

STRINGS_KIND = "liquid-routing registered strings, version 1"
MAP_KIND = "liquid-routing takeover map, version 2"
RETRY_KIND = "liquid-routing retry owed, version 1"
REQUIRED_MEANINGS = ("latest_sample", "latest_supply", "latest_heat", "cumulative_sample", "cumulative_supply",
                     "cumulative_heat", "cumulative_sample_free_energy", "cumulative_buffer_free_energy")
LABELLED_PAIR = "labelled twins True"
LEDGER_UNITS = {"energy": "pJ", "work": "pJ", "local": "fmol", "outside": "fmol", "total": "fmol",
                "wash_ions": "fmol", "charge": "C", "electrode": "C", "global_charge": "C"}  # CRITERIA §3.7, M1


def _dict(value):
    return value if isinstance(value, dict) else {}


class Note:
    """A strings note, read and checked by parse (amendment 5, L3)."""

    def __init__(self, path):
        self.path = path
        self.loaded = sjson.load(path)
        self.faults = []
        self.sites = sjson.dup_sites(self.loaded.obj) if self.loaded.dups else {}
        self.choices = {}
        self._resolved = None
        obj = self.obj
        if self.loaded.error:
            self.faults.append(self.loaded.error)
        if self.loaded.dups:
            self.faults.append("duplicate keys at %s (amendment 7, item 2)" % ", ".join(self.loaded.dups[:5]))
        if obj.get("kind") != STRINGS_KIND:
            self.faults.append("kind is not %r" % STRINGS_KIND)
        if not sjson.is_hex(obj.get("revision"), 40):
            self.faults.append("revision is not 40 hex digits")
        lift = obj.get("lift_revision", "absent")
        if not (lift is None or sjson.is_hex(lift, 40)):
            self.faults.append("lift_revision is not null or 40 hex digits")
        ids = obj.get("ids")
        if not (isinstance(ids, dict) and all(isinstance(ids.get(k), str) for k in ("solver", "router", "wash"))):
            self.faults.append("ids does not hold the strings solver, router and wash")
        for key in ("operators", "heat_ids", "ledgers", "pairs"):
            if not isinstance(obj.get(key), dict):
                self.faults.append("%s is not an object" % key)
        for run, ops in _dict(obj.get("operators")).items():
            if not (isinstance(ops, list) and all(isinstance(x, str) for x in ops) and ops == sorted(ops)):
                self.faults.append("operators of %r is not a sorted list of strings" % run)
        for run, value in _dict(obj.get("heat_ids")).items():
            if not isinstance(value, str):
                self.faults.append("heat_ids of %r is not a string" % run)
        for ledger, unit in _dict(obj.get("ledgers")).items():
            if not isinstance(unit, str):
                self.faults.append("the unit of ledger %r is not a string" % ledger)
            elif ledger in LEDGER_UNITS and LEDGER_UNITS[ledger] != unit:
                self.faults.append("ledger %r has unit %r, not CRITERIA §3.7's %r" % (ledger, unit,
                                                                                         LEDGER_UNITS[ledger]))
        if "energy" not in _dict(obj.get("ledgers")):
            self.faults.append("ledgers does not name the energy ledger (amendment 5, V6)")
        for pair, digest in _dict(obj.get("pairs")).items():
            if not sjson.is_hex(digest, 64):
                self.faults.append("the hash of pair %r is not 64 hex digits" % pair)
        # two pairs sharing a hash are amendment 7 item 8's case (both refused, their digests compared), in arm7.py
        self.refused = list(self.faults)  # amendment 7, item 2; the phase's departures are added by the caller

    def set_choices(self, choices):
        self.choices = dict(choices or {})
        self._resolved = None

    @property
    def obj(self):
        if not isinstance(self.loaded.obj, dict):
            return {}
        if not self.sites:
            return self.loaded.obj
        if self._resolved is None:
            self._resolved = sjson.resolve_dups(self.loaded.obj, self.choices)
        return self._resolved

    @property
    def sha256(self):
        return self.loaded.sha256

    @property
    def revision(self):
        return self.obj.get("revision")

    @property
    def lift_revision(self):
        return self.obj.get("lift_revision")

    def ids(self, key):
        return _dict(self.obj.get("ids")).get(key)

    @property
    def operators(self):
        return _dict(self.obj.get("operators"))

    @property
    def heat_ids(self):
        return _dict(self.obj.get("heat_ids"))

    @property
    def ledgers(self):
        return {k: v for k, v in _dict(self.obj.get("ledgers")).items() if isinstance(v, str)}

    @property
    def pairs(self):
        return _dict(self.obj.get("pairs"))

    def check_runs(self, registry, phase_runs, arms_with_heat_ids):
        """``operators`` has every registered run of its phase exactly; ``heat_ids`` every run of arms 1 to 6."""
        faults = []
        expected = sorted(n for n in phase_runs if not registry.runs[n].retry)
        listed = sorted(self.operators)
        if listed != expected:
            extra = sorted(set(listed) - set(expected))
            absent = sorted(set(expected) - set(listed))
            faults.append("operators departs from the phase's registered runs (absent %s, extra %s)"
                          % (absent[:5], extra[:5]))
        wanted = sorted(n for n in expected if registry.runs[n].arm in arms_with_heat_ids)
        if sorted(self.heat_ids) != wanted:
            faults.append("heat_ids departs from the phase's registered runs of arms 1 to 6")
        return faults

    def expected_for(self, registry, run, key):
        """The note's value for a run; a retry run's is its world's and heat's (amendment 5, L3)."""
        table = self.operators if key == "operators" else self.heat_ids
        if run.name in table:
            return table[run.name], None
        if not run.retry:
            return None, "the note holds no %s for %r" % (key, run.name)
        values = []
        for other in registry.runs.values():
            if other.world == run.world and other.heat == run.heat and not other.retry and other.name in table:
                value = table[other.name]
                if value not in values:
                    values.append(value)
        if len(values) != 1:
            return None, "the note gives %d values of %s for %r's world and heat" % (len(values), key, run.name)
        return values[0], None


NOTE_KEYS = ("kind", "revision", "lift_revision", "ids", "operators", "heat_ids", "ledgers", "pairs")


def note_layout_problems(loaded):
    """L3's layout by structure alone, for the lead's meaningless sample before the judge's tag (amendment 5, L3:
    "The judge parses a meaningless sample of each layout (L1, L3) before its tag"; the protocol's §5, step 7): keys,
    nesting and types, the kind's string and the hex forms, and no value's meaning (a sample's ledger names and
    units are placeholders, so neither the energy ledger nor CRITERIA §3.7's units are asked of it)."""
    if loaded.error:
        return [loaded.error]
    problems = []
    if loaded.dups:
        problems.append("duplicate keys at %s (amendment 5, C16)" % ", ".join(loaded.dups[:5]))
    obj = loaded.obj
    if not isinstance(obj, dict):
        return problems + ["the file is not an object"]
    missing = [k for k in NOTE_KEYS if k not in obj]
    extra = sorted(k for k in obj if k not in NOTE_KEYS)
    if missing or extra:
        problems.append("its keys are not L3's (missing %s, extra %s)" % (missing, extra))
    if obj.get("kind") != STRINGS_KIND:
        problems.append("kind is not %r" % STRINGS_KIND)
    if not sjson.is_hex(obj.get("revision"), 40):
        problems.append("revision is not 40 hex digits")
    if "lift_revision" in obj and not (obj["lift_revision"] is None or sjson.is_hex(obj["lift_revision"], 40)):
        problems.append("lift_revision is not null or 40 hex digits")
    ids = obj.get("ids")
    if not (isinstance(ids, dict) and sorted(ids) == ["router", "solver", "wash"]
            and all(isinstance(v, str) for v in ids.values())):
        problems.append("ids is not {solver, router, wash} of strings")
    operators = obj.get("operators")
    if not (isinstance(operators, dict) and all(isinstance(v, list) and all(isinstance(x, str) for x in v)
                                                and v == sorted(v) for v in operators.values())):
        problems.append("operators is not an object of sorted lists of strings")
    for key in ("heat_ids", "ledgers"):
        value = obj.get(key)
        if not (isinstance(value, dict) and all(isinstance(v, str) for v in value.values())):
            problems.append("%s is not an object of strings" % key)
    pairs = obj.get("pairs")
    if not (isinstance(pairs, dict) and all(sjson.is_hex(v, 64) for v in pairs.values())):
        problems.append("pairs is not an object of 64 hex digits")
    return problems


class Map:
    """``takeover_map.json`` (amendment 5, L1): its layout checked by parse. A fault of the file refuses every pair
    it binds, whose digests are still compared as it reads (amendment 7, item 2; the reading note's J24)."""

    def __init__(self, path):
        self.path = path
        self.loaded = sjson.load(path)
        self.faults = []
        self.sites = sjson.dup_sites(self.loaded.obj) if self.loaded.dups else {}
        self.choices = {}
        self._resolved = None
        obj = self.obj
        if self.loaded.error:
            self.faults.append(self.loaded.error)
        if self.loaded.dups:
            self.faults.append("duplicate keys at %s (amendment 7, item 2)" % ", ".join(self.loaded.dups[:5]))
        if obj.get("kind") != MAP_KIND:
            self.faults.append("kind is not %r" % MAP_KIND)
        if not isinstance(obj.get("pairs"), dict):
            self.faults.append("pairs is not an object")

    def set_choices(self, choices):
        self.choices = dict(choices or {})
        self._resolved = None

    @property
    def obj(self):
        if not isinstance(self.loaded.obj, dict):
            return {}
        if not self.sites:
            return self.loaded.obj
        if self._resolved is None:
            self._resolved = sjson.resolve_dups(self.loaded.obj, self.choices)
        return self._resolved

    @property
    def sha256(self):
        return self.loaded.sha256

    def pair(self, name):
        pairs = self.obj.get("pairs")
        return pairs.get(name) if isinstance(pairs, dict) else None

    @staticmethod
    def pair_problems(entry, pair_name):
        """Departures of one pair's map from L1 and V5. Any one refuses the pair."""
        problems = []
        if not isinstance(entry, dict):
            return ["the map has no entry for the pair"]
        paths = entry.get("definition_paths")
        if not (isinstance(paths, dict) and all(isinstance(paths.get(s), list) for s in ("wash", "router"))):
            problems.append("definition_paths is not {wash: [...], router: [...]}")
        else:
            for side in ("wash", "router"):
                for pointer in paths[side]:
                    if not isinstance(pointer, str) or pointer == "":
                        problems.append("a %s pointer is empty or not a string (L1)" % side)
        records = entry.get("records")
        if not isinstance(records, dict):
            problems.append("records is not an object")
            records = {}
        for meaning, record in records.items():
            if not (isinstance(record, dict) and isinstance(record.get("wash"), str)
                    and isinstance(record.get("router"), str)):
                problems.append("record %r is not {wash, router, index}" % meaning)
                continue
            index = record.get("index", "absent")
            if not (index is None or (isinstance(index, list)
                                      and all(i is None or (isinstance(i, int) and not isinstance(i, bool))
                                              for i in index))):
                problems.append("record %r's index is not null or a list of integers and nulls" % meaning)
        required = list(REQUIRED_MEANINGS) + (["label_removals"] if pair_name == LABELLED_PAIR else [])
        for meaning in required:
            if meaning not in records:
                problems.append("the required meaning %r is not given (V5)" % meaning)
        for key in ("both_differ", "router_only"):
            value = entry.get(key)
            if not (isinstance(value, dict) and all(isinstance(r, str) and r for r in value.values())):
                problems.append("%s is not an object of reasons" % key)
        wash_only = entry.get("wash_only")
        if not isinstance(wash_only, dict):
            problems.append("wash_only is not an object")
            wash_only = {}
        marked = []
        for array, item in wash_only.items():
            if not (isinstance(item, dict) and isinstance(item.get("reason"), str) and item.get("reason")
                    and isinstance(item.get("record"), bool)):
                problems.append("wash_only %r is not {reason, record}" % array)
                continue
            if item["record"]:
                marked.append(array)
        if len(marked) > 1:
            problems.append("wash_only marks %d arrays as records; at most one (V5)" % len(marked))
        washes = {r.get("wash") for m, r in records.items() if m in required and isinstance(r, dict)}
        for array in marked:
            if array in washes:
                problems.append("wash_only's marked array %r is a required meaning's wash (V5)" % array)
        return problems


def write_retry_owed(path, phase, names):
    """``retry_owed.json`` (amendment 5, L2), always written, empty when nothing is owed (reading J26)."""
    record = {"kind": RETRY_KIND, "phase": phase, "runs": sorted(names)}
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(sjson.dump_record(record))
    return record


def read_retry_owed(path, phase):
    loaded = sjson.load(path)
    faults = []
    obj = loaded.obj if isinstance(loaded.obj, dict) else {}
    if loaded.error or loaded.dups:
        faults.append(loaded.error or "duplicate keys")
    if obj.get("kind") != RETRY_KIND or obj.get("phase") != phase:
        faults.append("not a phase-%d retry_owed.json" % phase)
    runs = obj.get("runs")
    if not (isinstance(runs, list) and all(isinstance(x, str) for x in runs) and runs == sorted(runs)):
        faults.append("runs is not a sorted list of names")
        runs = []
    return runs, faults, loaded.sha256


SAMPLE_NOTE = re.compile(r"^FORMAT-SAMPLE-(REGENERATED-)?SHA256SUMS-\d{4}-\d{2}-\d{2}$")


def read_sample_hashes(path):
    """A note of the format sample's sha256s in ``SHA256SUMS`` form (amendment 7, item 9, which replaces reading
    J25's names): a sha256 in 64 lowercase hex digits, two spaces, and the file's path relative to the sample's root,
    with ``/`` between parts and any depth. Returns {path: sha256}; ``read_sample_note`` also returns its faults."""
    return read_sample_note(path)[0]


def read_sample_note(path):
    hashes, faults = {}, []
    if path is None:
        return hashes, faults
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = handle.read().split("\n")
    except (OSError, UnicodeDecodeError) as exc:
        return hashes, ["the note cannot be read: %s" % exc.__class__.__name__]
    if not SAMPLE_NOTE.match(os.path.basename(path)):
        faults.append("its name is not FORMAT-SAMPLE-SHA256SUMS-<yyyy-mm-dd> or "
                      "FORMAT-SAMPLE-REGENERATED-SHA256SUMS-<yyyy-mm-dd> (amendment 7, item 9)")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    for line in lines:
        digest, name = line[:64], line[66:]
        if not (len(line) > 66 and line[64:66] == "  " and re.fullmatch(r"[0-9a-f]{64}", digest)):
            faults.append("a line is not a lowercase sha256, two spaces and a path: %r" % line[:90])
            continue
        parts = name.split("/")
        if name.startswith("/") or any(p in ("", ".", "..") for p in parts) or "\\" in name:
            faults.append("a path is not relative to the sample's root with / between parts: %r" % name)
            continue
        if name in hashes:
            faults.append("a path is listed twice: %r" % name)
            continue
        hashes[name] = digest
    return hashes, faults


def check_sample_note(root, path):
    """Amendment 7, item 9, before the judge's tag: every line of the note is recomputed, and every file of the
    sample (each table, each folder's SHA256SUMS, each record and the README) is listed. Returns the departures."""
    hashes, faults = read_sample_note(path)
    for name, digest in sorted(hashes.items()):
        target = os.path.join(root, *name.split("/"))
        try:
            with open(target, "rb") as handle:
                actual = hashlib.sha256(handle.read()).hexdigest()
        except OSError:
            faults.append("%s: listed and absent" % name)
            continue
        if actual != digest:
            faults.append("%s: its sha256 is not the note's" % name)
    for folder, _dirs, names in os.walk(root):
        for name in names:
            relative = os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")
            if relative not in hashes:
                faults.append("%s: a file of the sample that the note does not list" % relative)
    return faults


PHASE2_KIND_KEYS = ("entry", "rests_on")


def read_not_judged(path):
    """The lead's phase-2 note (amendment 7, item 11): ``{"entries": [{"entry": "<run>|<readout>|<class>",
    "rests_on": "<run>|<readout>|<class>"}]}``. Returns (citations, faults); a citation is (entry, rests_on), each
    split into its three parts. A refused file sets nothing aside: every arm 6 entry is then judged."""
    if path is None:
        return [], []
    loaded = sjson.load(path)
    if loaded.error or loaded.dups:
        return [], ["the phase-2 note is refused: %s" % (loaded.error or "duplicate keys (amendment 7, item 2)")]
    obj = loaded.obj
    if not (isinstance(obj, dict) and set(obj) == {"entries"} and isinstance(obj["entries"], list)):
        return [], ["the phase-2 note is not {\"entries\": [...]} (amendment 7, item 11)"]
    citations, faults = [], []
    for item in obj["entries"]:
        if not (isinstance(item, dict) and set(item) == set(PHASE2_KIND_KEYS)
                and all(isinstance(item[k], str) for k in PHASE2_KIND_KEYS)):
            faults.append("an entry is not {entry, rests_on} of strings: %r" % (item,))
            continue
        parts = [item[k].split("|") for k in PHASE2_KIND_KEYS]
        if any(len(p) != 3 or not all(p) for p in parts):
            faults.append("an entry or its citation is not <run>|<readout>|<class>: %r" % (item,))
            continue
        citations.append((tuple(parts[0]), tuple(parts[1])))
    return citations, faults
