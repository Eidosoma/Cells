"""The engine table's reader and C0 on it (CRITERIA.md section 3.0; TABLE.md; RULES.md section 7).

`read_table_folder` reads `table/` (or `table-retry/`) with its `SHA256SUMS`; `check_entry` runs C0 on one
entry. The same code reads the format sample in a structure-only mode (TABLE.md section 6): keys, nesting and
types, with no number, no echo value and no registered list or length.
"""

import copy
import hashlib
import math
import os
import re

import numpy as np

from criteria import bits
from model import ZERO_RATE_RUN, Family
from strictjson import StrictJSONError, is_int, is_number, is_real, load_bytes

TABLE_KIND = "cells.fr38_v3.engine_table@1"
UNITS = {"amount": "fmol", "energy": "pJ", "time": "s", "volume": "pL"}
ENTRY_KEYS = ["status", "run", "role", "step_s", "steps", "t", "series", "events", "inputs", "definition",
              "execution", "energy_check", "checks", "restart", "host_patch", "refusal", "source", "record",
              "record_sha256"]  # execution: amendment 1, item 1
SOURCE_KEYS = {"engine_revision": str, "checkout_dirty": bool, "snapshot": str, "snapshot_patch_sha256": str,
               "python": str, "numpy": str, "scipy": str, "jax": str, "blas_threads": int, "machine": str}
REFUSAL_KINDS = ("domain", "definition", "check", "harness")
HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
SUMS_LINE = re.compile(r"^([0-9a-f]{64})  (\S(?:.*\S)?)$")
REL_ECHO = 1e-12
FIRST_KEYS = ("2.0", "1.0", "0.5")
RETRY_KEYS = ("1.0", "0.5", "0.25")
PARTS = ("part 1", "part 2")

# TABLE.md section 3.1's integer-typed keys, as path patterns ("*" matches one ID)
INT_PATHS = [
    ("species", "*", "valence"), ("species", "*", "moieties", "*"), ("pools", "*", "machines_copies"),
    ("chains", "*", "template_copies"), ("chains", "*", "residues"), ("chains", "*", "stages"),
    ("chains", "*", "draws", "*"), ("chains", "*", "releases", "*"), ("chains", "*", "release", "initial_copies"),
    ("exports", "*", "coupling", "*"), ("replacements", "[]", "generation"),
]


def _is_int_path(path):
    for pat in INT_PATHS:
        if len(pat) == len(path) and all(p == "*" or p == x for p, x in zip(pat, path)):
            return True
    return False


# ---------------------------------------------------------------------- the echo (TABLE.md section 3.1)
def echo_block(fam, run):
    """The family block's echoed keys, as `run`'s role reads them back (before a plant's change)."""
    b = fam.block
    e = {"grid": {"horizon_s": b["grid"]["horizon_s"], "output_every_s": b["grid"]["output_every_s"]},
         "places": {q: {"kind": v["kind"], "volume_pL": v["volume_pL"]} for q, v in b["places"].items()},
         "patches": {p: {k: v[k] for k in ("inside", "outside", "area_m2", "permeability")}
                     for p, v in b["patches"].items()},
         "species": {s: {k: v[k] for k in ("valence", "standard_mu_RT", "moieties") if k in v}
                     for s, v in b["species"].items()},
         "starts": {q: {r: {"fmol": x["fmol"]} for r, x in rows.items()} for q, rows in b["starts"].items()},
         "templates": {t: {"slot": v["slot"],
                           "starts_fmol": {r: {"fmol": x["fmol"]} for r, x in v["starts_fmol"].items()},
                           "rates": {r: {"value": x["value"]} for r, x in v["rates"].items()}}
                       for t, v in b["templates"].items()},
         "pools": {p: {"cell": v["cell"], "machines_copies": v["machines_copies"]} for p, v in b["pools"].items()},
         "chains": copy.deepcopy(b["chains"]),
         "degradations": {d: {"row": v["row"], "place": v["place"], "monomer": v["monomer"],
                              "k_per_s": {"value": v["k_per_s"]["value"]}} for d, v in b["degradations"].items()},
         "outside_degradations": {d: {"row": v["row"], "node": v["node"], "monomer": v["monomer"],
                                      "k_per_s": {"value": v["k_per_s"]["value"]}}
                                  for d, v in b["outside_degradations"].items()},
         "exports": {x: {"row": v["row"], "chain": v["chain"], "cell": v["cell"], "patch": v["patch"],
                         "node": v["node"], "coupling": copy.deepcopy(v["coupling"]),
                         "saturation_mM": copy.deepcopy(v["saturation_mM"]),
                         "k_E_per_s": {"value": v["k_E_per_s"]["value"]}} for x, v in b["exports"].items()},
         "replacements": [{"time_s": r["time_s"], "slot": r["slot"], "template": r["template"],
                           "generation": r["generation"]} for r in b["replacements"]],
         "labels": {k: copy.deepcopy(b["labels"][k]) for k in ("rows", "declared", "in_force", "initial",
                                                               "producers")},
         "windows": {w: {"from_s": v["from_s"], "to_s": v["to_s"]} for w, v in b["windows"].items()}}
    if fam.has_zero_rate(run):
        for d, v in fam.block["zero_rate_route"].items():
            e["degradations"][d] = {"row": v["row"], "place": v["place"], "monomer": v["monomer"],
                                    "k_per_s": {"value": v["k_per_s"]["value"]}}
    return e


def expected_echo(fam, run, part=None, step=None):
    """TABLE.md section 3.1's echo for a run (and part), with `step_s` at `inputs.grid.step_s` and Pa1's
    `labels.schedules` as {source: the change's schedule list} (amendment 1, item 13). Returns (echo, [])."""
    r = fam.runs[run]
    held = []
    honest = run
    while fam.runs[honest]["role"] == "plant":
        honest = fam.runs[honest]["judged_as"]
    e = echo_block(fam, honest)
    hr = fam.runs[honest]
    if hr["role"] == "twin":
        e["labels"] = None
        del e["windows"]
    if hr["role"] == "restart" and part == "part 1":
        e["grid"]["horizon_s"] = fam.block["restart"]["checkpoint_s"]
    if step is not None:
        e["grid"]["step_s"] = step
    if r["role"] == "plant" and r["plant_kind"] == "world data":
        ch = r["change"]
        done = False
        for key, val in ch.items():
            m = re.fullmatch(r"zero_rate_route\.([^.]+)\.k_per_s", key)
            if m:
                e["degradations"][m.group(1)]["k_per_s"]["value"] = val["value"]
                done = True
        if "declared" in ch and "producers" in ch:
            e["labels"]["declared"] = copy.deepcopy(ch["declared"])
            e["labels"]["producers"] = copy.deepcopy(ch["producers"])
            e["labels"]["schedules"] = {ch["source_entry"]["source"]: copy.deepcopy(ch["schedule"])}
            done = True
        if not done:
            raise ValueError(f"{run}: a world-data change the judge cannot read")
    return e, held


def compare_echo(expected, actual, structure_only=False):
    """Compare an entry's `inputs` with the expected echo. Returns (faults, held)."""
    faults, held = [], []

    def walk(x, y, path):
        if isinstance(x, dict):
            if not isinstance(y, dict):
                faults.append(f"inputs/{'/'.join(path)}: not an object")
                return
            for k in x:
                if k not in y:
                    faults.append(f"inputs/{'/'.join(path + (k,))}: missing")
                else:
                    walk(x[k], y[k], path + (k,))
            for k in y:
                if k not in x:
                    faults.append(f"inputs/{'/'.join(path + (k,))}: a key outside the echo (with exactly "
                                  f"these keys, amendment 1, item 6)")
            return
        if isinstance(x, list):
            if not isinstance(y, list):
                faults.append(f"inputs/{'/'.join(path)}: not a list")
                return
            if not structure_only and len(x) != len(y):
                faults.append(f"inputs/{'/'.join(path)}: {len(y)} entries, not {len(x)}")
                return
            for i, (a, b) in enumerate(zip(x, y)):
                walk(a, b, path + ("[]",) if path and path[-1] == "replacements" else path + (str(i),))
            return
        if x is None:
            if y is not None:
                faults.append(f"inputs/{'/'.join(path)}: not null")
            return
        if isinstance(x, bool):
            if type(y) is not bool or (not structure_only and y != x):
                faults.append(f"inputs/{'/'.join(path)}: {y!r}, not {x!r}")
            return
        if isinstance(x, str):
            if not isinstance(y, str) or (not structure_only and y != x):
                faults.append(f"inputs/{'/'.join(path)}: {y!r}, not {x!r}")
            return
        if is_number(x):
            if _is_int_path(path):
                if not is_int(y):
                    faults.append(f"inputs/{'/'.join(path)}: an integer-typed key not holding a JSON integer")
                elif not structure_only and y != x:
                    faults.append(f"inputs/{'/'.join(path)}: {y!r}, not {x!r}")
                return
            if not is_number(y):
                faults.append(f"inputs/{'/'.join(path)}: not a number")
                return
            if structure_only:
                return
            if x == 0:
                if y != 0:
                    faults.append(f"inputs/{'/'.join(path)}: {y!r}, not the declared zero")
            elif abs(y - x) > REL_ECHO * abs(x):
                faults.append(f"inputs/{'/'.join(path)}: {y!r} departs from {x!r} by more than 1e-12 relative")
            return
        faults.append(f"inputs/{'/'.join(path)}: an unexpected value")

    walk(expected, actual, ())
    return faults, held


# ---------------------------------------------------------------------- SHA256SUMS and the sample notes
def parse_sums(text):
    """sha256sum's text form. Returns (name -> hash, malformed lines, names listed twice)."""
    out, bad, dup = {}, [], []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        m = SUMS_LINE.match(line)
        if not m:
            bad.append(n)
            continue
        h, name = m.group(1), m.group(2)
        if name in out:
            dup.append(name)
        out[name] = h
    return out, bad, dup


def read_sums(folder):
    """A table folder's SHA256SUMS: (name -> hash) with malformed and duplicated names left out."""
    path = os.path.join(folder, "SHA256SUMS")
    if not os.path.exists(path):
        return {}, ["SHA256SUMS is absent: every table of the folder is missing from it"]
    with open(path, "rb") as handle:
        raw = handle.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {}, ["SHA256SUMS is not UTF-8"]
    sums, bad, dup = parse_sums(text)
    notes = [f"SHA256SUMS line {n} is malformed" for n in bad]
    for name in dup:
        notes.append(f"SHA256SUMS names {name} twice: it is left missing from the list")
        sums.pop(name, None)
    return sums, notes


def read_sample_note(path):
    """One of the lead's format-sample notes (RULES.md section 16). Returns (path -> hash, faults)."""
    faults = []
    if not os.path.exists(path):
        return {}, [f"{os.path.basename(path)} is missing"]
    with open(path, "rb") as handle:
        raw = handle.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {}, [f"{os.path.basename(path)} is not UTF-8"]
    sums, bad, dup = parse_sums(text)
    faults += [f"{os.path.basename(path)} line {n} is malformed" for n in bad]
    faults += [f"{os.path.basename(path)} names {name} twice" for name in dup]
    return sums, faults


# The lead's two notes (the lead's ruling on Q8): FORMAT-SAMPLE-SHA256SUMS-<date> for the sample parsed before
# the judge's tag, FORMAT-SAMPLE-REGENERATED-SHA256SUMS-<date> for the one regenerated at the registration tag;
# a second note on one date takes -2.
SAMPLE_NOTE = re.compile(r"^FORMAT-SAMPLE-(REGENERATED-)?SHA256SUMS-(\d{4}-\d{2}-\d{2})(?:-(\d+))?$")


class NoteStop(Exception):
    """A sample note the judge cannot read: the judgement stops before any table is read."""


def sample_notes(spec_dir):
    """Every note matching either pattern directly in the spec folder: [(name, regenerated, date, n, sums)].
    Raises NoteStop, naming the file and the line, at a malformed line, a note that is not UTF-8, or a path
    listed twice."""
    out = []
    for name in sorted(os.listdir(spec_dir)):
        m = SAMPLE_NOTE.match(name)
        if not m:
            continue
        sums, faults = read_sample_note(os.path.join(spec_dir, name))
        if faults:
            raise NoteStop("; ".join(faults))
        out.append((name, bool(m.group(1)), m.group(2), int(m.group(3) or 1), sums))
    return out


def sample_hashes(spec_dir):
    """The union of every sample note's hashes: a registered table with one of them is refused."""
    return sorted({h for *_, sums in sample_notes(spec_dir) for h in sums.values()})


def pre_tag_note(spec_dir):
    """The latest FORMAT-SAMPLE-SHA256SUMS note (by date, then by its -n), or None."""
    notes_ = [x for x in sample_notes(spec_dir) if not x[1]]
    return max(notes_, key=lambda x: (x[2], x[3])) if notes_ else None


# ---------------------------------------------------------------------- an entry
class Entry:
    def __init__(self, family, run, key, raw):
        self.family, self.run, self.key, self.raw = family, run, key, raw
        self.faults = []     # C0 faults: each refuses this rung
        self.held = []       # (question, what): results that rest on an open question
        self.flags = []      # recorded for the checker; fail nothing
        self.t = None
        self.series = {}
        self.hash_refused = False
        self.departing = []      # an honest run's departing execution: energy_check or execution (amendment 1)
        self.at_parse = False    # refused at parse: reading 4's forms
        self.plant_departs = []  # a plant's execution departing: a definition beyond its change (unscorable)

    @property
    def c0_refused(self):
        return bool(self.faults)

    @property
    def status(self):
        return self.raw.get("status") if isinstance(self.raw, dict) else None

    @property
    def refusal_kind(self):
        ref = self.raw.get("refusal") if isinstance(self.raw, dict) else None
        return ref.get("kind") if isinstance(ref, dict) else None


def entry_grid(fam, run, key, retry=False):
    """The output times of an entry (TABLE.md section 3), and its step."""
    r = fam.runs[run]
    honest = r
    while honest["role"] == "plant":
        honest = fam.runs[honest["judged_as"]]
    if key in PARTS:
        step = 0.25 if retry else 0.5
        cp = fam.block["restart"]["checkpoint_s"]
        if key == "part 1":
            return [t for t in fam.times if t <= cp], step
        return [t for t in fam.times if t >= cp], step
    return list(fam.times), float(key)


def compare_execution(filed, actual):
    """Amendment 1, item 1: an entry's `execution` against its family's filed keys, leaf for leaf: integers,
    strings and booleans exactly, other numbers bit for bit, every key both ways. Returns the departing paths."""
    out = []

    def walk(x, y, path):
        if isinstance(x, dict):
            if not isinstance(y, dict):
                out.append(path or "<top>")
                return
            for k in sorted(set(x) | set(y)):
                if k not in x or k not in y:
                    out.append(f"{path}/{k}")
                else:
                    walk(x[k], y[k], f"{path}/{k}")
            return
        if isinstance(x, list):
            if not isinstance(y, list) or len(x) != len(y):
                out.append(path or "<top>")
                return
            for i, (a, b) in enumerate(zip(x, y)):
                walk(a, b, f"{path}[{i}]")
            return
        if type(x) is not type(y):
            out.append(path or "<top>")
        elif isinstance(x, float):
            if bits(x) != bits(y):
                out.append(path or "<top>")
        elif x != y:
            out.append(path or "<top>")

    walk(filed, actual, "")
    return out


def check_entry(fam, run, key, raw, retry=False, structure_only=False, labelled=None, exec_keys=None):
    """C0 on one entry (RULES.md section 7.2). `exec_keys` is the family's filed execution keys (amendment 1,
    item 1), or None where no note is filed. Returns an Entry."""
    ent = Entry(fam.name, run, key, raw)
    f = ent.faults
    if not isinstance(raw, dict):
        f.append("the entry is not an object")
        return ent
    for k in ENTRY_KEYS:
        if k not in raw:
            f.append(f"key {k} is missing")
    if f:
        return ent
    r = fam.runs.get(run)
    status = raw["status"]
    if status not in ("completed", "refused"):
        f.append(f"status {status!r}")
    if not isinstance(raw["run"], str) or (not structure_only and raw["run"] != run):
        f.append(f"run {raw['run']!r} is not the entry's name")
    if not isinstance(raw["role"], str) or (r is not None and not structure_only and raw["role"] != r["role"]):
        f.append(f"role {raw['role']!r} is not the run's role")
    # step_s and steps
    if not is_real(raw["step_s"]):
        f.append("step_s is not a JSON real")
    if not is_int(raw["steps"]):
        f.append("steps is not a JSON integer")
    grid, step = (None, None)
    if r is not None and not structure_only:
        grid, step = entry_grid(fam, run, key, retry)
        if is_real(raw["step_s"]) and bits(raw["step_s"]) != bits(step):
            f.append(f"step_s {raw['step_s']!r} is not the rung's step {step!r}")
        if is_int(raw["steps"]):
            span = grid[-1] - (grid[0] if key == "part 2" else 0.0)
            if raw["steps"] not in (int(round(fam.horizon / step)), int(round(span / step))):
                ent.flags.append(f"steps {raw['steps']} departs from the horizon over the step")
    # status and refusal
    ref = raw["refusal"]
    if status == "completed" and ref is not None:
        f.append("a completed entry with a refusal")
    if status == "refused":
        if not isinstance(ref, dict) or any(k not in ref for k in ("kind", "message", "time_s")):
            f.append("a refused entry without {kind, message, time_s}")
        else:
            if ref["kind"] not in REFUSAL_KINDS:
                f.append(f"refusal kind {ref['kind']!r}")
            if not isinstance(ref["message"], str):
                f.append("refusal message is not a string")
            # time_s by kind (reading 5): null at definition; a real at domain and check (the failing row's
            # time); at harness the last row's time, or null when no row was written
            ts_ = ref["time_s"]
            if ts_ is not None and not is_real(ts_):
                f.append("refusal time_s is not a JSON real or null")
            elif ref["kind"] == "definition" and ts_ is not None:
                f.append("refusal time_s is not null at kind definition, a refusal at parse (reading 5)")
            elif ref["kind"] in ("domain", "check") and ts_ is None:
                f.append(f"refusal time_s is null at kind {ref['kind']}, which records the failing row's time "
                         f"(reading 5)")
        if raw["t"] != [] or raw["series"] != {}:
            f.append("a refused entry with rows: a refused run has none (amendment 1, item 9)")
    # An entry refused at parse is one of refusal kind definition (reading 5). It takes reading 4's forms, and only
    # it: inputs null, definition the submitted declaration, execution null, events [], a part 2's restart null,
    # energy_check null. Every other kind keeps the forms of a parsed run.
    at_parse = status == "refused" and isinstance(ref, dict) and ref.get("kind") == "definition"
    ent.at_parse = at_parse
    # t
    t = raw["t"]
    if not isinstance(t, list) or not all(is_real(x) for x in t):
        f.append("t is not a list of JSON reals")
    elif not structure_only and grid is not None:
        if status == "completed":
            if len(t) != len(grid) or any(bits(a) != bits(b) for a, b in zip(t, grid)):
                f.append("t is not the run's output grid (a missing or moved output)")
    ent.t = t if isinstance(t, list) else []
    # series
    series = raw["series"]
    if not isinstance(series, dict):
        f.append("series is not an object")
    else:
        for name, vals in series.items():
            if not isinstance(vals, list) or not all(is_real(v) for v in vals):
                f.append(f"series {name} is not a list of JSON reals (an integer, null or other value)")
            elif isinstance(t, list) and len(vals) != len(t):
                f.append(f"series {name} has {len(vals)} values for {len(t)} outputs")
        if r is not None and not structure_only and status == "completed":
            lab = r["labelled"] if labelled is None else labelled
            needed = fam.table_series(run, labelled=lab)
            for name in needed:
                if name not in series:
                    f.append(f"series {name} is missing (a missing readout)")
        ent.series = {n: np.asarray(v, dtype=np.float64) for n, v in series.items()
                      if isinstance(v, list) and all(is_real(x) for x in v)}
    # source
    src = raw["source"]
    if not isinstance(src, dict):
        f.append("source is not an object")
    else:
        for k, typ in SOURCE_KEYS.items():
            if k not in src:
                f.append(f"source lacks {k}")
            elif typ is int and not is_int(src[k]):
                f.append(f"source {k} is not a JSON integer")
            elif typ is bool and type(src[k]) is not bool:
                f.append(f"source {k} is not a boolean")
            elif typ is str and not isinstance(src[k], str):
                f.append(f"source {k} is not a string")
        if src.get("checkout_dirty") is True:
            f.append("source checkout_dirty is true")
        empty = hashlib.sha256(b"").hexdigest()
        if isinstance(src.get("snapshot_patch_sha256"), str) and src["snapshot_patch_sha256"] != empty:
            ent.flags.append("snapshot_patch_sha256 is not the sha256 of an empty file")
    # record
    if not isinstance(raw["record"], str):
        f.append("record is not a string")
    if not isinstance(raw["record_sha256"], str) or not HEX64.match(raw["record_sha256"]):
        f.append("record_sha256 is not 64 hexadecimal digits")
    # events
    ev = raw["events"]
    if not isinstance(ev, list):
        f.append("events is not a list")
    elif at_parse:
        if ev != []:
            f.append("events is not [] at a refusal at parse (reading 4)")
    else:
        for x in ev:
            if not isinstance(x, dict) or any(k not in x for k in ("kind", "time_s", "slot", "template",
                                                                     "generation")):
                f.append("an event without {kind, time_s, slot, template, generation}")
            elif not is_real(x["time_s"]):
                f.append("an event's time_s is not a JSON real")
            elif not is_int(x["generation"]):
                f.append("an event's generation is not a JSON integer (amendment 1, item 6)")
        if not structure_only and r is not None:
            want = fam.block["replacements"]
            if len(ev) != len(want):
                f.append(f"events hold {len(ev)} events, not the registered {len(want)}")
            else:
                for x, w in zip(ev, want):
                    if not isinstance(x, dict) or x.get("kind") != "replacement":
                        f.append("an event that is not a replacement")
                        continue
                    for k in ("slot", "template"):
                        if x.get(k) != w[k]:
                            f.append(f"an event's {k} {x.get(k)!r} is not the registered {w[k]!r}")
                    if not is_real(x.get("time_s")) or bits(x["time_s"]) != bits(w["time_s"]):
                        f.append(f"an event's time {x.get('time_s')!r} is not the registered {w['time_s']!r}")
                    if x.get("generation") != w["generation"]:
                        f.append(f"an event's generation {x.get('generation')!r} is not {w['generation']!r}")
    # energy_check
    ec = raw["energy_check"]
    if at_parse:
        if ec is not None:
            f.append("energy_check is not null at a refusal at parse (reading 4)")
    elif ec is not None and (not isinstance(ec, dict) or any(k not in ec for k in ("id", "cap", "other"))):
        f.append("energy_check is neither null nor {id, cap, other}")
    elif r is not None and not structure_only:
        want = r["energy_check"]
        if want is None and ec is not None:
            ent.flags.append("a plant run with an energy check")
        elif want is not None:
            if ec is None or ec["id"] != want["id"] or not is_real(ec["cap"]) or bits(ec["cap"]) != bits(want["cap"]):
                ent.departing.append("energy_check departs from CRITERIA.md section 1's")
    if isinstance(ec, dict) and "cap" in ec and not is_real(ec["cap"]):
        f.append("energy_check cap is not a JSON real")
    # checks: a JSON object at a completed entry (amendment 1, item 2), null at a refused one (reading 5); the type
    # rule does not reach inside it
    if status == "completed" and not isinstance(raw["checks"], dict):
        f.append("checks is not a JSON object (amendment 1, item 2)")
    if status == "refused" and raw["checks"] is not None:
        f.append("checks is not null at a refused entry (reading 5)")
    # restart
    rs = raw["restart"]
    part2 = key == "part 2"
    if at_parse:
        if rs is not None:
            f.append("restart is not null at a refusal at parse (reading 4)")
    elif part2:
        if not isinstance(rs, dict) or any(k not in rs for k in ("time_s", "step_index", "through")):
            f.append("part 2 without {time_s, step_index, through}")
        else:
            if not is_real(rs["time_s"]):
                f.append("restart time_s is not a JSON real")
            if not is_int(rs["step_index"]):
                f.append("restart step_index is not a JSON integer")
            if not structure_only and is_real(rs["time_s"]) and rs["time_s"] != fam.block["restart"]["checkpoint_s"]:
                ent.flags.append(f"restart time_s {rs['time_s']!r} is not the checkpoint")
    elif rs is not None:
        f.append("restart is not null outside a part 2")
    # host_patch
    hp = raw["host_patch"]
    is_patch = r is not None and r.get("plant_kind") == "in-process patch"
    if structure_only:
        if hp is not None and (not isinstance(hp, dict) or any(k not in hp for k in ("id", "target", "change"))):
            f.append("host_patch is neither null nor {id, target, change}")
    elif is_patch:
        if not isinstance(hp, dict) or any(k not in hp for k in ("id", "target", "change")):
            f.append("a patch plant without host_patch {id, target, change}")
        elif hp["id"] != run:
            f.append(f"host_patch id {hp['id']!r} is not the plant's name")
    elif hp is not None:
        f.append("host_patch is not null outside a patch plant")
    # inputs
    inp = raw["inputs"]
    if at_parse:
        if inp is not None:
            f.append("inputs is not null at a refusal at parse: nothing was parsed to read back (reading 4)")
        if not isinstance(raw["definition"], dict):
            f.append("definition does not hold the submitted declaration at a refusal at parse (reading 4)")
    elif not isinstance(inp, dict):
        f.append("inputs is not an object")
    elif r is not None and not structure_only:
        exp, _ = expected_echo(fam, run, key if key in PARTS else None, step)
        faults, _ = compare_echo(exp, inp, structure_only)
        f += faults
    # execution (amendment 1, item 1): an object, null only at a refusal at parse; the type rule stays outside it
    ex = raw["execution"]
    if at_parse:
        if ex is not None:
            f.append("execution is not null at a refusal at parse")
    elif not isinstance(ex, dict):
        f.append("execution is not an object")
    elif r is not None and not structure_only:
        if exec_keys is None:
            ent.flags.append("no EXECUTION-KEYS note: execution is not compared")
        else:
            dep = compare_execution(exec_keys, ex)
            if dep:
                what = f"execution departs from the family's filed keys at {dep[:5]}"
                if r["role"] == "plant":
                    ent.plant_departs.append(what)
                else:
                    ent.departing.append(what)
    return ent


# ---------------------------------------------------------------------- a folder
class TableFolder:
    def __init__(self, folder, retry=False):
        self.folder = folder
        self.retry = retry
        self.notes = []
        self.tables = {}      # family -> parsed table
        self.entries = {}     # (run, key) -> Entry
        self.missing = set()  # (run, key)
        self.ignored = []     # judge plants' entries
        self.unregistered = []
        self.capped_families = set()
        self.hash_refused = set()
        self.file_faults = {}


def read_table_folder(folder, inputs, families=("A", "C", "D"), retry=False, expected_runs=None,
                      refused_hashes=(), structure_only=False, exec_keys=None):
    """Read a table folder and run C0 on every entry. `expected_runs` (retry only) maps a family to the runs
    the retry re-makes; `refused_hashes` are the format sample's hashes, refused in judgement; `exec_keys`
    maps a family to its filed execution keys (amendment 1, item 1), None where no note is filed."""
    out = TableFolder(folder, retry)
    sums, notes = read_sums(folder) if not structure_only else ({}, [])
    out.notes += notes
    for name in families:
        fam = Family(name, inputs)
        path = os.path.join(folder, f"table_{name}.json")
        if not os.path.exists(path):
            if structure_only:
                out.notes.append(f"table_{name}.json is absent")  # TABLE.md section 6 does not require it
            else:
                out.file_faults[name] = "the table file is missing"
            continue
        with open(path, "rb") as handle:
            raw = handle.read()
        digest = hashlib.sha256(raw).hexdigest()
        hash_refused = False
        if not structure_only:
            fname = f"table_{name}.json"
            if fname not in sums or sums[fname] != digest:
                hash_refused = True
                out.notes.append(f"{fname} is refused for its SHA256SUMS")
            if digest in set(refused_hashes):
                out.file_faults[name] = "the table's sha256 is one of the format sample's"
                continue
        try:
            data = load_bytes(raw, path)
        except StrictJSONError as exc:
            out.file_faults[name] = exc.fault
            continue
        out.tables[name] = data
        top = _check_top(data, name, structure_only)
        if top:
            out.file_faults[name] = "; ".join(top)
            continue
        if hash_refused:
            out.hash_refused.add(name)
        registered = fam.runs
        jp = set(fam.judge_plants)
        wanted = {}
        for run, r in registered.items():
            if retry:
                if expected_runs is None or run not in expected_runs.get(name, ()):
                    continue
                keys = PARTS if r["role"] == "restart" else RETRY_KEYS
            else:
                keys = tuple(r["keys"])
            wanted[run] = keys
        for run, keyed in data["runs"].items():
            if run in jp:
                out.ignored.append((name, run))
                continue
            if not structure_only and run not in registered:
                out.unregistered.append((name, run))
                out.capped_families.add(name)
                continue
            if not isinstance(keyed, dict):
                out.file_faults.setdefault(name, f"run {run!r} is not an object")
                continue
            for key, raw_entry in keyed.items():
                if structure_only:
                    ent = check_entry(fam, run if run in registered else None, key, raw_entry,
                                      retry=retry, structure_only=True) if run in registered else \
                        _structure_entry(fam, run, key, raw_entry)
                else:
                    if run not in wanted:
                        continue
                    if key not in wanted[run]:
                        ent = Entry(name, run, key, raw_entry)
                        ent.faults.append(f"key {key!r} is not one of the run's registered keys")
                    else:
                        ent = check_entry(fam, run, key, raw_entry, retry=retry,
                                          exec_keys=(exec_keys or {}).get(name))
                ent.hash_refused = hash_refused
                out.entries[(run, key)] = ent
        listed = set()
        for pair in data["missing"]:
            if (isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, str) for x in pair)):
                listed.add(tuple(pair))
                if tuple(pair) in out.entries:
                    out.entries[tuple(pair)].faults.append("the entry is also listed as missing")
        if not structure_only:
            for run, keys in wanted.items():
                for key in keys:
                    if (run, key) not in out.entries:
                        out.missing.add((run, key))
    return out


def _structure_entry(fam, run, key, raw_entry):
    ent = check_entry(fam, None, key, raw_entry, structure_only=True)
    ent.run = run
    return ent


def _check_top(data, name, structure_only):
    faults = []
    if not isinstance(data, dict):
        return ["the table is not an object"]
    for k in ("kind", "family", "runs", "missing", "units"):
        if k not in data:
            faults.append(f"top-level key {k} is missing")
    if faults:
        return faults
    if data["kind"] != TABLE_KIND:
        faults.append(f"kind {data['kind']!r}")
    if not structure_only and data["family"] != name:
        faults.append(f"family {data['family']!r} is not {name}")
    if not isinstance(data["runs"], dict):
        faults.append("runs is not an object")
    if not isinstance(data["missing"], list) or not all(
            isinstance(p, list) and len(p) == 2 and all(isinstance(x, str) for x in p) for p in data["missing"]):
        faults.append("missing is not a list of [run, key] pairs")
    if not isinstance(data["units"], dict) or any(data["units"].get(k) != v for k, v in UNITS.items()):
        faults.append("units are not TABLE.md section 2's")
    return faults
