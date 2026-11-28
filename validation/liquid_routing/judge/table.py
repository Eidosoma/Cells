"""The reader for TABLE.md's engine tables, with its structure-only mode (TABLE.md §4).

One code path reads the format sample and the registered tables. In structure-only mode it checks keys,
nesting and types and reads no number. In full mode it also matches rows to the registered outputs and
classifies every fault by what follows from it (CRITERIA.md §4 as amendments 4 and 5 extend it):

- **integrity** (the file cannot be read as one table: unreadable, or its sha256 is a line of either of the lead's
  notes of the format sample's): every run in the file is refused and nothing of it is judged (reading J03's
  second part; amendment 7, items 3 and 9);
- **sums** (its sha256 is missing from or departs from SHA256SUMS, or it holds a duplicate key): every run in the
  file is refused, its readouts judged and a fail standing (reading J03's first part; amendment 7, item 2, under
  which an entry that a repeated key reaches is formed from each of the key's occurrences);
- **echo**: the run is not the registered one, so it is refused and nothing of it is judged;
- **provenance**: the run is refused, its readouts are judged, and a fail stands;
- **readout**: that readout is refused, and the rest of the run is judged;
- **flag**: recorded for the checker, and refuses nothing.
"""

import math
import os

from . import sjson, num
from .num import dec

KIND = "liquid-routing engine table, version 1"
UNITS = {"amount": "fmol", "volume": "pL", "energy": "pJ", "time": "s"}
REFUSAL_KINDS = ("domain", "definition", "check", "harness")
SOURCE_KEYS = {"engine_revision": str, "checkout_dirty": bool, "snapshot": str, "snapshot_patch_sha256": str,
               "python": str, "numpy": str, "scipy": str, "jax": str, "blas_threads": int, "machine": str}
ENTRY_KEYS = ("status", "world", "heat", "variant", "solver", "heat_id", "operators", "step_s", "steps", "t",
              "series", "events", "inputs", "definition", "checks", "restart", "digests", "host_patch",
              "largest_ion_change_fmol", "refusal", "source", "record", "record_sha256")
ECHO_KEYS = ("inputs", "solver", "heat", "heat_id", "operators")
EXCHANGE_KEYS = ("kind", "time_s", "node", "before", "sample", "supplied", "heat")
DELIVERY_KEYS = ("kind", "time_s", "volume", "amount", "loss", "resident", "arriving")
TIME_MATCH = num.Decimal("1e-12")  # amendment 5, C7 and R5: within 10⁻¹² of it (reading J18: absolute)


def is_num(value):
    return sjson.is_number(value)


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def finite(value):
    return sjson.is_finite_number(value)


# --- structure: keys, nesting and types, no number ------------------------------------------------------


def _type_problems(entry, path):
    """Departures of one run entry from TABLE.md §3, as (key, what): keys, nesting and types only."""
    problems = []
    if not isinstance(entry, dict):
        return [("", "an entry that is not an object")]
    for key in ENTRY_KEYS:
        if key not in entry:
            problems.append((key, "missing"))
    def want(key, ok, what):
        if key in entry and not ok(entry[key]):
            problems.append((key, what))
    want("status", lambda v: v in ("completed", "refused"), "not \"completed\" or \"refused\"")
    want("world", lambda v: isinstance(v, str), "not a string")
    want("heat", lambda v: v in ("exact", "default"), "not \"exact\" or \"default\"")
    want("variant", lambda v: v is None or isinstance(v, str), "not a string or null")
    want("solver", lambda v: isinstance(v, str), "not a string")
    want("heat_id", lambda v: isinstance(v, str), "not a string")
    want("operators", lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v), "not a list of strings")
    want("step_s", finite, "not a finite number")
    want("steps", is_int, "not an integer")
    want("t", lambda v: isinstance(v, list) and all(is_num(x) for x in v), "not a list of numbers")
    want("series", lambda v: isinstance(v, dict) and all(isinstance(s, list) for s in v.values()),
         "not an object of lists")
    if isinstance(entry.get("series"), dict):
        for name, values in entry["series"].items():
            if isinstance(values, list) and not all(is_num(x) for x in values):
                problems.append(("series/" + name, "holds a value that is not a number"))
    want("events", lambda v: isinstance(v, list) and all(isinstance(x, dict) for x in v), "not a list of objects")
    if isinstance(entry.get("events"), list):
        for index, event in enumerate(entry["events"]):
            problems.extend(("events/%d/%s" % (index, k), w) for k, w in event_problems(event))
    want("inputs", lambda v: isinstance(v, dict), "not an object")
    want("restart", lambda v: v is None or (isinstance(v, dict) and finite(v.get("time_s"))
                                            and is_int(v.get("step_index")) and isinstance(v.get("through"), str)),
         "not null or {time_s, step_index, through}")
    want("digests", lambda v: isinstance(v, dict) and all(sjson.is_hex(x, 64) for x in v.values()),
         "not an object of sha256s")
    want("host_patch", lambda v: v is None or (isinstance(v, dict) and isinstance(v.get("id"), str)
                                               and isinstance(v.get("change"), str)), "not null or {id, change}")
    want("largest_ion_change_fmol", finite, "not a finite number")
    want("refusal", refusal_ok, "not null or {kind, message, time_s}")
    want("source", lambda v: isinstance(v, dict), "not an object")
    if isinstance(entry.get("source"), dict):
        for key, kind in SOURCE_KEYS.items():
            value = entry["source"].get(key)
            ok = is_int(value) if kind is int else isinstance(value, kind)
            if not ok:
                problems.append(("source/" + key, "missing or not %s" % kind.__name__))
    want("record", lambda v: isinstance(v, str) and v != "", "not a non-empty string")
    want("record_sha256", lambda v: sjson.is_hex(v, 64), "not 64 hex digits")
    del path
    return problems


def refusal_ok(value):
    if value is None:
        return True
    if not isinstance(value, dict):
        return False
    if value.get("kind") not in REFUSAL_KINDS or not isinstance(value.get("message"), str):
        return False
    time_s = value.get("time_s")
    if value["kind"] == "check":
        return finite(time_s)
    return time_s is None


def event_problems(event):
    kind = event.get("kind")
    problems = []
    if kind == "exchange":
        for key in EXCHANGE_KEYS:
            if key not in event:
                problems.append((key, "missing"))
        for key in ("before", "sample", "supplied"):
            if key in event and not (isinstance(event[key], dict) and all(is_num(v) for v in event[key].values())):
                problems.append((key, "not an object of numbers"))
        for key in ("time_s", "heat"):
            if key in event and not is_num(event[key]):
                problems.append((key, "not a number"))
        if "node" in event and not isinstance(event["node"], str):
            problems.append(("node", "not a string"))
    elif kind == "delivery":
        for key in DELIVERY_KEYS:
            if key not in event:
                problems.append((key, "missing"))
        if "amount" in event and not (isinstance(event["amount"], dict)
                                      and all(is_num(v) for v in event["amount"].values())):
            problems.append(("amount", "not an object of numbers"))
        for key in ("time_s", "volume", "loss", "resident", "arriving"):
            if key in event and not is_num(event[key]):
                problems.append((key, "not a number"))
    else:
        problems.append(("kind", "not \"exchange\" or \"delivery\""))
    return problems


def top_problems(obj, expected_arm=None, structure_only=False):
    problems = []
    if not isinstance(obj, dict):
        return [("", "the file is not an object")]
    for key in ("kind", "arm", "runs", "missing", "units"):
        if key not in obj:
            problems.append((key, "missing"))
    if "kind" in obj and obj["kind"] != KIND:
        problems.append(("kind", "not %r" % KIND))
    if structure_only:
        # the reading note's G22: the sample's arm is a meaningless integer, and the structure-only parse reads no
        # number, so J04's check of arm against the file's name is not part of it
        if "arm" in obj and not is_int(obj["arm"]):
            problems.append(("arm", "not an integer"))
    elif "arm" in obj and not (is_int(obj["arm"]) and 0 <= obj["arm"] <= 7):
        problems.append(("arm", "not an integer 0 to 7"))
    elif expected_arm is not None and obj.get("arm") != expected_arm:
        problems.append(("arm", "not the file name's arm %d" % expected_arm))
    if "runs" in obj and not isinstance(obj["runs"], dict):
        problems.append(("runs", "not an object"))
    if "missing" in obj and not (isinstance(obj["missing"], list) and all(isinstance(x, str) for x in obj["missing"])):
        problems.append(("missing", "not a list of strings"))
    if "units" in obj and obj["units"] != UNITS:
        problems.append(("units", "not %r" % (UNITS,)))
    return problems


# --- files and folders ---------------------------------------------------------------------------------


class TableFile:
    def __init__(self, folder, name):
        self.folder = folder
        self.name = name
        self.path = os.path.join(folder, name)
        self.loaded = sjson.load(self.path)
        self.integrity = []      # nothing of the file is judged (reading J03; amendment 7, item 3)
        self.sums = []           # every run refused, its readouts judged, a fail stands (J03; amendment 7, item 2)
        self.flags = []
        self.sites = {}          # amendment 7, item 2: each repeated key whose occurrences differ, and how many
        self.choices = {}        # the occurrence each site takes in the combination being judged
        self._resolved = None

    @property
    def label(self):
        return os.path.basename(os.path.normpath(self.folder)) + "/" + self.name

    def set_choices(self, choices):
        """Judge the combination of occurrences ``choices`` names (amendment 7, item 2)."""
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
    def top(self):
        """TABLE §2's top level, read on the occurrence being judged (reading J04)."""
        if self.loaded.obj is None:
            return []
        return top_problems(self.obj if isinstance(self.loaded.obj, dict) else self.loaded.obj,
                            arm_of_name(self.name))

    def runs(self):
        runs = self.obj.get("runs")
        return runs if isinstance(runs, dict) else {}

    def missing(self):
        missing = self.obj.get("missing")
        return [x for x in missing if isinstance(x, str)] if isinstance(missing, list) else []


def read_sums(folder):
    """A folder's SHA256SUMS: {name: sha256}, or None if absent. Malformed lines are returned too."""
    path = os.path.join(folder, "SHA256SUMS")
    if not os.path.exists(path):
        return None, []
    sums, bad = {}, []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if len(line) > 66 and sjson.is_hex(line[:64], 64) and line[64:66] == "  ":
                sums[line[66:]] = line[:64].lower()
            else:
                bad.append(line)
    return sums, bad


def table_names(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(n for n in os.listdir(folder) if n.startswith("table_arm") and n.endswith(".json"))


def arm_of_name(name):
    stem = name[len("table_arm"):-len(".json")]
    return int(stem) if stem.isdigit() else None


def read_folder(folder, sample_hashes=()):
    """Every table of a folder, with its integrity checked (TABLE.md §1 and §4)."""
    files = []
    sums, bad = read_sums(folder)
    for name in table_names(folder):
        table = TableFile(folder, name)
        if table.loaded.error:
            table.integrity.append("unreadable: %s" % table.loaded.error)
        elif table.loaded.dups:
            # amendment 7, item 2: refused as a table whose hash departs is (C16 refuses the file), every entry that
            # can be formed from it judged, from each occurrence of a repeated key, a fail standing
            table.sums.append("duplicate keys at %s (amendment 5, C16; amendment 7, item 2)"
                              % ", ".join(table.loaded.dups[:5]))
            table.sites = sjson.dup_sites(table.loaded.obj)
        if sums is None:
            table.flags.append(("SHA256SUMS", "absent: recorded and flagged, refuses nothing by itself"))
        elif table.loaded.sha256 is not None:
            listed = sums.get(name)
            if listed is None:
                table.sums.append("its sha256 is missing from the folder's SHA256SUMS (TABLE §1)")
            elif listed != table.loaded.sha256:
                table.sums.append("its sha256 departs from the folder's SHA256SUMS (TABLE §1)")
        if table.loaded.sha256 in set(sample_hashes):
            # amendment 7, items 3 and 9: a line of either note; every run refused, nothing of it judged
            table.integrity.append("its sha256 is a line of the lead's notes of the format sample (TABLE.md §4; "
                                   "amendment 7, items 3 and 9)")
        for line in bad:
            table.flags.append(("SHA256SUMS", "malformed line %r" % line[:80]))
        files.append(table)
    return files


# --- the structure-only mode (TABLE.md §4) ----------------------------------------------------------------


def entry_kinds(name, entry, folder_label):
    kinds = []
    if not isinstance(entry, dict):
        return ["unreadable"]
    status = entry.get("status")
    refusal = entry.get("refusal") if isinstance(entry.get("refusal"), dict) else None
    if status == "completed":
        kinds.append("completed")
    if status == "refused" and refusal:
        kinds.append("refused " + str(refusal.get("kind")))
        if refusal.get("kind") == "check":
            kinds.append("stopped")
    if isinstance(entry.get("restart"), dict):
        kinds.append("restart")
    if isinstance(entry.get("host_patch"), dict):
        kinds.append("plant")
    if entry.get("variant") == "no router":
        kinds.append("twin (no router)")
    series = entry.get("series") if isinstance(entry.get("series"), dict) else {}
    if any(k.startswith("label_") for k in series):
        kinds.append("labelled")
    if isinstance(entry.get("digests"), dict) and entry["digests"]:
        kinds.append("arm 7 side")
    if name.endswith(" retry") or "retry" in folder_label:
        kinds.append("retry")
    return kinds


def structure_report(folders, sample_hashes_note=None):
    """Parse a format sample in structure-only mode: hashes, keys, nesting, types; the kinds found."""
    report = {"files": {}, "kinds": {}, "departures": [], "hashes": {}}
    for folder in folders:
        sums, _bad = read_sums(folder)
        for table in read_folder(folder):
            label = table.label
            report["hashes"][label] = table.loaded.sha256
            for cause in table.integrity + table.sums:
                if "format sample" not in cause:
                    report["departures"].append({"file": label, "run": None, "key": "", "what": cause})
            if sample_hashes_note is not None:
                noted = sample_hashes_note.get(label) or sample_hashes_note.get(table.name)
                if noted != table.loaded.sha256:
                    report["departures"].append({"file": label, "run": None, "key": "",
                                                 "what": "its sha256 is not the one the lead's note records"})
            top = top_problems(table.obj, arm_of_name(table.name), structure_only=True) \
                if table.loaded.obj is not None else []
            for key, what in top:
                report["departures"].append({"file": label, "run": None, "key": key, "what": what})
            arm = arm_of_name(table.name)  # G22: the sample's own arm is a meaningless number
            for name, entry in sorted(table.runs().items()):
                for key, what in _type_problems(entry, name):
                    report["departures"].append({"file": label, "run": name, "key": key, "what": what})
                for kind in entry_kinds(name, entry, label):
                    tag = "arm %s: %s" % (arm, kind) if kind == "completed" else kind
                    report["kinds"][tag] = report["kinds"].get(tag, 0) + 1
            report["files"][label] = {"runs": len(table.runs()), "missing": len(table.missing()),
                                      "sums_listed": sums is not None and table.name in (sums or {})}
    return report


# --- full mode: a run's entry, its rows and its faults ------------------------------------------------------


class Found:
    """What the phase's tables hold for one registered run."""

    def __init__(self, run):
        self.run = run
        self.entry = None
        self.file = None
        self.places = []          # every (file label, "runs" or "missing") the name is found in
        self.integrity = []       # nothing of it is judged
        self.echo = []            # nothing of it is judged
        self.provenance = []      # refused; readouts judged; a fail stands
        self.pair_faults = []     # arm 7: the pair is refused, its digests compared, a fail standing (amendment 7, 8)
        self.flags = []           # (key, what)
        self.readout = {}         # (series, time index or None) → cause
        self.rows = {}            # registered output time (Decimal) → row index
        self.extra_rows = []
        self.t = []
        self.series = {}
        self.occurrences = 0      # how many of the phase's files hold it in their runs (amendment 7, item 4)

    @property
    def present(self):
        return self.entry is not None and not self.integrity

    @property
    def missing(self):
        return self.entry is None

    @property
    def judged_at_all(self):
        """Its readouts can be judged: present, its file is established and its echo is the registered one."""
        return self.present and not self.echo

    @property
    def status(self):
        return self.entry.get("status") if isinstance(self.entry, dict) else None

    @property
    def refusal(self):
        value = self.entry.get("refusal") if isinstance(self.entry, dict) else None
        return value if isinstance(value, dict) else None

    @property
    def refusal_kind(self):
        return self.refusal.get("kind") if self.refusal else None

    @property
    def stopped(self):
        return self.status == "refused" and self.refusal_kind == "check"

    @property
    def completed(self):
        return self.status == "completed"

    @property
    def refused(self):
        """Refused by any route: missing, its file, its echo, its provenance, or a refusal entry."""
        return (self.missing or bool(self.integrity) or bool(self.echo) or bool(self.provenance)
                or self.status != "completed")

    def value(self, series, time):
        """The run's double for a series at a registered output, or None (and the cause) if it is not formed."""
        for key in ((series, time), (series, None), ("*", time), ("*", None)):
            if key in self.readout:
                return None, self.readout[key]
        values = self.series.get(series)
        if values is None:
            return None, "series %s is absent" % series
        index = self.rows.get(time)
        if index is None:
            return None, "no row at the registered output %s s" % num.fmt(time, 12)
        value = values[index]
        if value is None:
            return None, "the value at %s s is missing or mistyped" % num.fmt(time, 12)
        if not math.isfinite(value):
            return None, "the value at %s s is not finite (D5)" % num.fmt(time, 12)
        return value, None

    def all_rows(self, series):
        """Every row of a series (class N reads every row, amendment 5 C7)."""
        values = self.series.get(series)
        if values is None or (series, None) in self.readout:
            return None
        return list(zip(self.t, values))


def collect(registry, files, phase_runs, occurrence=None):
    """Find each of the phase's registered runs across all of its tables (amendment 5, V3). A name found more than
    once is refused with a provenance fault, and every entry under it is judged as that run (amendment 7, item 4):
    ``occurrence`` names the one judged in this combination, and the others are judged in theirs."""
    found = {name: Found(registry.runs[name]) for name in phase_runs}
    unknown = []
    for table in files:
        if table.loaded.obj is None:
            continue
        for name, entry in table.runs().items():
            if name in found:
                found[name].places.append((table, "runs", entry))
            else:
                unknown.append((table.label, name))
        for name in table.missing():
            if name in found:
                found[name].places.append((table, "missing", None))
    for name, item in found.items():
        in_runs = [(t, e) for t, kind, e in item.places if kind == "runs"]
        in_missing = [t for t, kind, _ in item.places if kind == "missing"]
        if not in_runs:
            continue
        choice = (occurrence or {}).get(name, 0)
        table, entry = in_runs[choice if 0 <= choice < len(in_runs) else 0]
        item.entry, item.file = entry, table
        item.occurrences = len(in_runs)
        item.integrity.extend(table.integrity)
        item.provenance.extend(table.sums)
        for key, what in table.top:
            item.provenance.append("its table's top level: %s %s" % (key, what))  # reading J04
        if len(in_runs) > 1 or in_missing:
            item.provenance.append("the name is found %d times in the phase's tables (amendment 7, item 4)"
                                   % len(item.places))
    return found, unknown


def row_match(item, outputs, restart_time=None):
    """Match rows to the registered outputs (amendment 5, C7); a restart's rows start at its time (A4 item 4)."""
    t = item.entry.get("t")
    if not isinstance(t, list):
        item.readout[("*", None)] = "t is not a list of numbers"
        return
    times = []
    for value in t:
        converted = sjson.as_double(value)
        times.append(converted)
    item.t = times
    if any(v is None or not math.isfinite(v) for v in times):
        item.provenance.append("t holds a value that is not a finite number")
    clean = [v for v in times if v is not None and math.isfinite(v)]
    if any(b <= a for a, b in zip(clean, clean[1:])):
        item.provenance.append("t does not strictly increase (amendment 5, C7)")
    claimed = {}
    for index, value in enumerate(times):
        if value is None or not math.isfinite(value):
            continue
        matched = None
        for _S, out in outputs:
            if num.absd(num.sub(dec(value), out)) <= TIME_MATCH:
                matched = out
                break
        if matched is None:
            item.extra_rows.append(value)
            continue
        claimed.setdefault(matched, []).append(index)
    for out, indexes in claimed.items():
        if len(indexes) > 1:
            item.readout[("*", out)] = "the registered output %s s is matched twice (C7)" % num.fmt(out, 12)
        else:
            item.rows[out] = indexes[0]
    del restart_time


def read_series(item):
    series = item.entry.get("series")
    if not isinstance(series, dict):
        item.readout[("*", None)] = "series is not an object"
        return
    length = len(item.t)
    for name, values in series.items():
        if not isinstance(values, list) or len(values) != length:
            item.readout[(name, None)] = "series %s is not a list as long as t" % name
            continue
        converted = []
        for value in values:
            double = sjson.as_double(value)
            converted.append(double)
        item.series[name] = converted


def message_numbers(entry):
    refusal = entry.get("refusal") if isinstance(entry, dict) else None
    return refusal.get("message") if isinstance(refusal, dict) else None
