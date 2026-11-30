"""The engine constants' dated note (CRITERIA.md section 7; RULES.md section 15).

The judge holds every engine constant as a symbol. It reads the values from the latest
`spec/ENGINE-CONSTANTS-<date>.json` and holds CRITERIA.md section 7's ceilings as its own literals. A note that is
missing or refused leaves every entry formed at the ceilings, with p = 2 for the one-way counters, a fail
standing, and FR-38 v3 at best inconclusive.
"""

import math
import os
import re

from strictjson import StrictJSONError, is_number, load_path

NOTE_KIND = "cells.fr38_v3.engine_constants@1"
CEILINGS = {"kappa_A": 64, "kappa_L": 64, "kappa_M": 256, "kappa_I": 64, "FLOOR_fmol": 1e-20, "kappa_R": 64}
P_FALLBACK = 2
VALUE_KEYS = ["kappa_A", "kappa_L", "kappa_M", "kappa_I", "FLOOR_fmol", "kappa_R", "p_int_E_fwd", "p_int_E_bwd"]
# A second note on one date takes -2, as the format-sample notes do; a bare date counts as 1
NOTE_NAME = re.compile(r"^ENGINE-CONSTANTS-(\d{4}-\d{2}-\d{2})(?:-(\d+))?\.json$")


class Constants:
    def __init__(self):
        self.path = None
        self.faults = []
        self.stops_registration = False
        self.values = {}

    @property
    def refused(self):
        return bool(self.faults)

    def for_family(self, family, n_labels):
        """The constants in use for a family: the note's, or the ceilings where the note is missing or refused."""
        if self.refused:
            v = dict(CEILINGS)
            v["p_oneway"] = P_FALLBACK
            v["kappa_M_expected"] = (n_labels + 1) / 2.0
            v["source"] = "ceilings (the note is missing or refused)"
            return v
        v = {k: self.values[k] for k in CEILINGS}
        v["p_oneway"] = self.values["p_int_E_fwd"]
        v["p_oneway_bwd"] = self.values["p_int_E_bwd"]
        v["kappa_M_expected"] = self.values["kappa_M_expected"][family]
        v["source"] = os.path.basename(self.path)
        return v


def latest_note(spec_dir):
    if not os.path.isdir(spec_dir):
        return None
    # The latest note: by date, then by its -n suffix
    names = sorted(((m.group(1), int(m.group(2) or 1)), n) for n in os.listdir(spec_dir) if (m := NOTE_NAME.match(n)))
    return os.path.join(spec_dir, names[-1][1]) if names else None


EXEC_KIND = "cells.fr38_v3.execution_keys@1"
EXEC_NAME = re.compile(r"^EXECUTION-KEYS-(\d{4}-\d{2}-\d{2})\.json$")
EXEC_TOP = ("kind", "date", "filed_by", "engine_revision", "families")
# Amendment 1, item 1 (engine fact E1): the parsed definition's execution block, less dt and energy_check
E1_INTEGERS = ("capacity", "extracellular_capacity", "membrane_capacity", "edge_capacity", "face_capacity",
               "channel_capacity", "max_steps", "max_trace_bytes")
E1_BOOLEANS = ("jit",)
E1_STRINGS = ("backend", "precision", "solver", "field_solver")
E1_SPECIES_MAP = ("material_balance_atol_fmol",)
E1_KEYS = E1_INTEGERS + E1_BOOLEANS + E1_STRINGS + E1_SPECIES_MAP


def e1_schema_faults(family, execution, species):
    """E1's fourteen keys and their types in one family's filed execution block. `species` are the family's
    declared species, the keys that `material_balance_atol_fmol` maps to numbers."""
    out = []
    for k in E1_KEYS:
        if k not in execution:
            out.append(f"family {family}'s execution lacks {k}")
    for k in execution:
        if k not in E1_KEYS:
            out.append(f"family {family}'s execution holds {k}, which is not one of E1's fourteen keys")
    for k in E1_INTEGERS:
        if k in execution and type(execution[k]) is not int:
            out.append(f"family {family}'s {k} is not a JSON integer")
    for k in E1_BOOLEANS:
        if k in execution and type(execution[k]) is not bool:
            out.append(f"family {family}'s {k} is not a boolean")
    for k in E1_STRINGS:
        if k in execution and not isinstance(execution[k], str):
            out.append(f"family {family}'s {k} is not a string")
    for k in E1_SPECIES_MAP:
        m = execution.get(k)
        if k in execution and not isinstance(m, dict):
            out.append(f"family {family}'s {k} is not an object")
        elif isinstance(m, dict):
            for sp, v in m.items():
                if species is not None and sp not in species:
                    out.append(f"family {family}'s {k} names {sp}, which is not a declared species")
                if not is_number(v) or isinstance(v, bool):
                    out.append(f"family {family}'s {k}.{sp} is not a number")
    return out


class ExecutionKeys:
    """The dated note of each family's execution keys and working size W (amendment 1, item 1)."""

    def __init__(self):
        self.path = None
        self.faults = []
        self.flags = []
        self.families = {}

    @property
    def refused(self):
        return bool(self.faults)

    def keys_for(self, family):
        return None if self.refused else self.families[family]["execution"]


def read_execution_keys(spec_dir, families, species=None):
    """`families` maps each family to (horizon_s, n_out), and `species` to its declared species. A note missing,
    malformed (unparseable, a duplicate key, a key or family missing, or an execution block departing from E1's
    fourteen keys and their types) or of another kind leaves no comparison, and FR-38 v3 at best inconclusive.
    The checker's two confirmations, max_steps covering the retry (ceil(horizon / 0.25 s) + 8) and
    max_trace_bytes covering R06's estimate at 0.25 s from W, are recorded as flags, never as a fault."""
    out = ExecutionKeys()
    path = None
    if spec_dir and os.path.isdir(spec_dir):
        names = sorted((m.group(1), n) for n in os.listdir(spec_dir) if (m := EXEC_NAME.match(n)))
        path = os.path.join(spec_dir, names[-1][1]) if names else None
    out.path = path
    if path is None:
        out.faults.append("the EXECUTION-KEYS note is missing")
        return out
    try:
        data, _ = load_path(path)
    except StrictJSONError as exc:
        out.faults.append(f"the EXECUTION-KEYS note is malformed: {exc.fault}")
        return out
    if not isinstance(data, dict) or any(k not in data for k in EXEC_TOP):
        out.faults.append(f"the EXECUTION-KEYS note is malformed: it lacks one of {list(EXEC_TOP)}")
        return out
    if data["kind"] != EXEC_KIND:
        out.faults.append(f"the EXECUTION-KEYS note's kind {data['kind']!r} is not {EXEC_KIND}")
        return out
    fams = data["families"]
    if not isinstance(fams, dict):
        out.faults.append("the EXECUTION-KEYS note is malformed: families is not an object")
        return out
    for f in families:
        e = fams.get(f)
        if not isinstance(e, dict) or not isinstance(e.get("execution"), dict) or type(e.get("W")) is not int:
            out.faults.append(f"the EXECUTION-KEYS note is malformed: family {f} lacks an execution object "
                              f"and an integer W")
            continue
        if e["W"] <= 0:
            out.faults.append(f"the EXECUTION-KEYS note is malformed: family {f}'s W is not positive")
        for fault in e1_schema_faults(f, e["execution"], (species or {}).get(f)):
            out.faults.append(f"the EXECUTION-KEYS note is malformed: {fault}")
    if out.faults:
        return out
    out.families = fams
    for f, (horizon, n_out) in families.items():
        ex, W = fams[f]["execution"], fams[f]["W"]
        S = math.ceil(horizon / 0.25)
        want_steps = S + 8
        if ex.get("max_steps") != want_steps:
            out.flags.append(f"{f}: max_steps {ex.get('max_steps')!r} is not ceil(horizon / 0.25 s) + 8 = "
                             f"{want_steps}")
        est = 8 * (W * (S + 1 + n_out) + 4 * (S + 1)) + 80 * (S + 1)
        mtb = ex.get("max_trace_bytes")
        if not (type(mtb) is int and mtb >= est):
            out.flags.append(f"{f}: max_trace_bytes {mtb!r} does not cover R06's estimate {est} at 0.25 s")
    return out


def read_constants(spec_dir=None, path=None, families=("A", "C", "D")):
    out = Constants()
    if path is None:
        path = latest_note(spec_dir) if spec_dir else None
    out.path = path
    if path is None or not os.path.exists(path):
        out.faults.append("the engine constants' note is missing")
        return out
    try:
        data, _ = load_path(path)
    except StrictJSONError as exc:
        out.faults.append(exc.fault)
        return out
    if not isinstance(data, dict):
        out.faults.append("the note is not a JSON object")
        return out
    if data.get("kind") != NOTE_KIND:
        out.faults.append(f"kind {data.get('kind')!r} is not {NOTE_KIND}")
    values = data.get("values")
    if not isinstance(values, dict):
        out.faults.append("the note has no values object")
        return out
    for k in VALUE_KEYS:
        v = values.get(k)
        if not is_number(v) or isinstance(v, bool) or not math.isfinite(v) or v <= 0:
            out.faults.append(f"value {k} is missing or not a positive finite number")
    exp = values.get("kappa_M_expected")
    if not isinstance(exp, dict):
        out.faults.append("kappa_M_expected is missing")
    else:
        for fam in families:
            v = exp.get(fam)
            if not is_number(v) or isinstance(v, bool) or not math.isfinite(v) or v <= 0:
                out.faults.append(f"kappa_M_expected lacks family {fam}")
    ceil = data.get("ceilings")
    if not isinstance(ceil, dict):
        out.faults.append("the note has no ceilings object")
    else:
        for k, c in CEILINGS.items():
            if ceil.get(k) != c:
                out.faults.append(f"ceiling {k} {ceil.get(k)!r} departs from CRITERIA.md section 7's {c!r}")
    for k, c in CEILINGS.items():
        v = values.get(k)
        if is_number(v) and not isinstance(v, bool) and v > c:
            out.faults.append(f"value {k} {v!r} is above its ceiling {c!r}: the registration stops")
            out.stops_registration = True
    if not out.faults:
        out.values = values
    return out
