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
NOTE_NAME = re.compile(r"^ENGINE-CONSTANTS-(\d{4}-\d{2}-\d{2})\.json$")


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
    names = sorted((m.group(1), n) for n in os.listdir(spec_dir) if (m := NOTE_NAME.match(n)))
    return os.path.join(spec_dir, names[-1][1]) if names else None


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
