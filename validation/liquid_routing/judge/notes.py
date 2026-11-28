"""The files outside the spec folder that the judge reads or writes (README's list; amendment 5, L1 to L3).

- the strings note (L3), the lead's: ``registered_strings.json`` and its phase-2 and rehearsal counterparts;
- ``takeover_map.json`` (L1, version 2), the builder's, and ``takeover_map_rehearsal.json``;
- ``retry_owed.json`` (L2), the judge's own;
- the lead's note of the format sample's sha256s (TABLE.md §4; its form is reading J25).
"""

import os

from . import sjson

STRINGS_KIND = "liquid-routing registered strings, version 1"
MAP_KIND = "liquid-routing takeover map, version 2"
RETRY_KIND = "liquid-routing retry owed, version 1"
REQUIRED_MEANINGS = ("latest_sample", "latest_supply", "latest_heat", "cumulative_sample", "cumulative_supply",
                     "cumulative_heat", "cumulative_sample_free_energy", "cumulative_buffer_free_energy")
LABELLED_PAIR = "labelled twins True"
LEDGER_UNITS = {"energy": "pJ", "work": "pJ", "local": "fmol", "outside": "fmol", "total": "fmol",
                "wash_ions": "fmol", "charge": "C", "electrode": "C", "global_charge": "C"}  # CRITERIA §3.7, M1


class Note:
    """A strings note, read and checked by parse (amendment 5, L3)."""

    def __init__(self, path):
        self.path = path
        self.loaded = sjson.load(path)
        self.faults = []
        obj = self.loaded.obj if isinstance(self.loaded.obj, dict) else {}
        self.obj = obj
        if self.loaded.error:
            self.faults.append(self.loaded.error)
        if self.loaded.dups:
            self.faults.append("duplicate keys at %s" % ", ".join(self.loaded.dups[:5]))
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
        for run, ops in (obj.get("operators") or {}).items():
            if not (isinstance(ops, list) and all(isinstance(x, str) for x in ops) and ops == sorted(ops)):
                self.faults.append("operators of %r is not a sorted list of strings" % run)
        for run, value in (obj.get("heat_ids") or {}).items():
            if not isinstance(value, str):
                self.faults.append("heat_ids of %r is not a string" % run)
        for ledger, unit in (obj.get("ledgers") or {}).items():
            if not isinstance(unit, str):
                self.faults.append("the unit of ledger %r is not a string" % ledger)
            elif ledger in LEDGER_UNITS and LEDGER_UNITS[ledger] != unit:
                self.faults.append("ledger %r has unit %r, not CRITERIA §3.7's %r" % (ledger, unit,
                                                                                         LEDGER_UNITS[ledger]))
        if "energy" not in (obj.get("ledgers") or {}):
            self.faults.append("ledgers does not name the energy ledger (amendment 5, V6)")
        for pair, digest in (obj.get("pairs") or {}).items():
            if not sjson.is_hex(digest, 64):
                self.faults.append("the hash of pair %r is not 64 hex digits" % pair)
        digests = list((obj.get("pairs") or {}).values())
        if len(set(digests)) != len(digests):
            self.faults.append("two pairs share a hash (amendment 5, V5: all six differ)")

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
        return (self.obj.get("ids") or {}).get(key)

    @property
    def operators(self):
        return self.obj.get("operators") or {}

    @property
    def heat_ids(self):
        return self.obj.get("heat_ids") or {}

    @property
    def ledgers(self):
        return self.obj.get("ledgers") or {}

    @property
    def pairs(self):
        return self.obj.get("pairs") or {}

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


class Map:
    """``takeover_map.json`` (amendment 5, L1): its layout checked by parse."""

    def __init__(self, path):
        self.path = path
        self.loaded = sjson.load(path)
        self.faults = []
        obj = self.loaded.obj if isinstance(self.loaded.obj, dict) else {}
        self.obj = obj
        if self.loaded.error:
            self.faults.append(self.loaded.error)
        if self.loaded.dups:
            self.faults.append("duplicate keys at %s" % ", ".join(self.loaded.dups[:5]))
        if obj.get("kind") != MAP_KIND:
            self.faults.append("kind is not %r" % MAP_KIND)
        if not isinstance(obj.get("pairs"), dict):
            self.faults.append("pairs is not an object")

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


def read_sample_hashes(path):
    """The lead's note of the format sample's sha256s: lines of a sha256, two spaces and a name (reading J25)."""
    hashes = {}
    if path is None:
        return hashes
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if len(line) > 66 and sjson.is_hex(line[:64], 64) and line[64:66] == "  ":
                hashes[line[66:]] = line[:64].lower()
    return hashes
