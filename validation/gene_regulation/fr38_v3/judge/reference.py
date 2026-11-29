"""The references' reader and C0 on them (CRITERIA.md section 3.0; SPEC.md sections 8 to 12; RULES.md section 6).

`read_reference` parses one reference file strictly, runs every C0 check, and returns a `Reference` with its
faults (each refuses the file), its held items (results that rest on an open question) and its parsed data.
"""

import hashlib
import math

import numpy as np

import plantdefs
from criteria import bits
from model import Family
from rulings import SCALE_TOLERANCE
from strictjson import StrictJSONError, is_number, is_real, load_bytes

REF_KIND = "cells.fr38_v3.reference@1"
UNITS = {"amount": "fmol", "energy": "pJ", "time": "s", "volume": "pL"}
TOP_KEYS = ["kind", "family", "inputs", "inputs_sha256", "units", "times_s", "runs", "plants", "method", "provenance"]
METHOD_KEYS = ["primary", "second", "tolerances", "safety_factor", "largest_difference_between_methods", "run_time_s"]
PROVENANCE_KEYS = ["revision", "dirty_paths", "writer_version", "python", "numpy", "scipy", "mpmath",
                   "sha256_of_this_file_excluded"]
PLANT_KEYS = ["plant", "run", "quantity", "time_s", "honest", "planted", "relative_distance", "scale",
              "distance_over"]
DISTANCE_OVER = ("stepped entries", "every output", "no stepped entry")   # amendment 1, item 8
ACCURACY_FACTOR = 1e-11

# SPEC.md sections 9 and 11: the checks each family reports, by name
CHECKS = {
    "A": ["membership_sum", "hold_identity", "per_producer_identity", "fate_row_identity", "node_identity",
          "machines_identity", "residues_identity", "moieties_identity", "removal_records_sum", "G_identity",
          "closed_form_pool0_R_s", "largest_x_E", "largest_y"],
    "C": ["membership_sum", "hold_identity", "per_producer_identity", "fate_row_identity", "node_identity",
          "machines_identity", "residues_identity", "moieties_identity", "G_identity", "largest_x_E", "largest_y"],
    "D": ["membership_sum", "hold_identity", "per_producer_identity", "fate_row_identity", "machines_identity",
          "residues_identity", "moieties_identity", "G_identity", "closed_form_pool0_R_s", "closed_form_pool0_R",
          "closed_form_window_R", "largest_y"],
}


def reference_runs(fam):
    """SPEC.md section 5: the runs a reference publishes: the family's judged runs."""
    return [n for n, r in fam.runs.items() if r["role"] == "judged"]


class Reference:
    def __init__(self, path, family):
        self.path = str(path)
        self.family = family
        self.faults = []
        self.held = []
        self.notes = []
        self.data = None
        self.runs = {}        # run -> {"series": {name: dict}, "survival": {(cohort, ts): dict}, "route2": {...}}
        self.plants = {}      # (plant, quantity) -> entry
        self.scale_departures = []

    @property
    def refused(self):
        return bool(self.faults)

    def fault(self, msg):
        self.faults.append(msg)


def _value_equal(a, b):
    """'Value for value' (RULES.md section 6, item 3)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if is_number(a) and is_number(b):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_value_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_value_equal(x, y) for x, y in zip(a, b))
    return a == b


def _first_difference(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}/{k}"
            d = _first_difference(a[k], b[k], f"{path}/{k}")
            if d:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}[len]"
        for i, (x, y) in enumerate(zip(a, b)):
            d = _first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if _value_equal(a, b) else (path or "<top>")


def read_reference(path, family_name, inputs, inputs_bytes, q18=True, scale_tolerance=SCALE_TOLERANCE):
    """Parse a reference file and run C0 on it.

    inputs, inputs_bytes: the inputs file in use (inputs.json, or invented_inputs.json for an invented file),
    parsed and as bytes. q18: the ruling on int_D_row at t = 0 (None while held). scale_tolerance: the ruling
    on C0's scale check (None while held: departures are reported and the check is held).
    """
    ref = Reference(path, family_name)
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
        data = load_bytes(raw, str(path))
    except (OSError, StrictJSONError) as exc:
        ref.fault(f"unreadable: {getattr(exc, 'fault', exc)}")
        return ref
    ref.data = data
    if not isinstance(data, dict):
        ref.fault("the file is not a JSON object")
        return ref
    for k in TOP_KEYS:
        if k not in data:
            ref.fault(f"missing key {k}")
    if ref.faults:
        return ref
    fam = Family(family_name, inputs)
    ref.model = fam

    # 1. kind and family
    if data["kind"] != REF_KIND:
        ref.fault(f"kind {data['kind']!r} is not {REF_KIND}")
    if data["family"] != family_name:
        ref.fault(f"family {data['family']!r} is not {family_name}")
    # 2. units
    units = data["units"]
    if not isinstance(units, dict):
        ref.fault("units is not an object")
    else:
        for k, v in UNITS.items():
            if units.get(k) != v:
                ref.fault(f"unit {k}: {units.get(k)!r}, not {v!r}")
        cf = units.get("copy_fmol")
        if not is_real(cf) or bits(cf) != bits(inputs["constants"]["copy_fmol"]):
            ref.fault(f"unit copy_fmol: {cf!r}, not the inputs' constant")
    # 3. inputs and inputs_sha256
    if not _value_equal(data["inputs"], fam.block):
        ref.fault(f"inputs depart from the family block at {_first_difference(data['inputs'], fam.block)}")
    want = hashlib.sha256(inputs_bytes).hexdigest()
    if data["inputs_sha256"] != want:
        ref.fault("inputs_sha256 is not the sha256 of the inputs file's bytes")
    # 4. times
    times = data["times_s"]
    if not (isinstance(times, list) and len(times) == fam.n_out and all(is_real(t) for t in times)
            and all(bits(a) == bits(b) for a, b in zip(times, fam.times))):
        ref.fault("times_s is not the family's output grid")
    # 5. runs
    runs = data["runs"]
    if not isinstance(runs, dict):
        ref.fault("runs is not an object")
        return ref
    for run in reference_runs(fam):
        if run not in runs:
            ref.fault(f"run {run!r} is missing")
            continue
        _read_run(ref, fam, run, runs[run], q18, scale_tolerance)
    # 13. plants
    _read_plants(ref, fam, data["plants"])
    # 14. method and provenance
    for block, keys in (("method", METHOD_KEYS), ("provenance", PROVENANCE_KEYS)):
        if not isinstance(data[block], dict):
            ref.fault(f"{block} is not an object")
            continue
        for k in keys:
            if k not in data[block]:
                ref.fault(f"{block} lacks {k}")
    return ref


def _expected_series(fam, run):
    if run == "D rate0" and fam.zero_rate:
        pub = fam.published(run)
        return {n: s for n, s in pub.items() if s.attrs.get("route") in fam.zero_rate}
    return fam.published(run)


def _read_run(ref, fam, run, entry, q18, scale_tolerance):
    if not isinstance(entry, dict):
        ref.fault(f"{run}: the entry is not an object")
        return
    for k in ("series", "survival", "route2", "checks"):
        if k not in entry:
            ref.fault(f"{run}: missing key {k}")
    if ref.faults and any(f.startswith(f"{run}: missing key") for f in ref.faults):
        return
    parsed = {"series": {}, "survival": {}, "route2": {}, "checks": entry["checks"]}
    ref.runs[run] = parsed
    expected = _expected_series(fam, run)
    series = entry["series"]
    if not isinstance(series, dict):
        ref.fault(f"{run}: series is not an object")
        return
    for name, s in expected.items():
        if name not in series:
            ref.fault(f"{run}: series {name} is missing")
            continue
        e = series[name]
        ok = _read_series(ref, fam, run, name, s, e, q18)
        if ok is not None:
            parsed["series"][name] = ok
    # Scales (item 8): formed on the reference's own values
    for name, s in expected.items():
        if name in parsed["series"]:
            _check_scale(ref, fam, run, name, s, parsed, scale_tolerance)
    # Survival and route 2 (items 10 and 11)
    if run == "D rate0" and fam.zero_rate:
        if entry["survival"] != [] or entry["route2"] != []:
            ref.fault(f"{run}: survival and route2 are not empty lists (reading 1, item 1)")
    else:
        _read_survival(ref, fam, run, entry["survival"], parsed, scale_tolerance)
        _read_route2(ref, fam, run, entry["route2"], parsed, scale_tolerance)
    # Checks (item 12)
    checks = entry["checks"]
    if not isinstance(checks, dict):
        ref.fault(f"{run}: checks is not an object")
    else:
        for name in CHECKS[fam.name]:
            if name not in checks:
                ref.fault(f"{run}: check {name} is missing")
        if "largest_x_E" in CHECKS[fam.name] and isinstance(checks.get("largest_x_E"), dict):
            for eid in fam.exports:
                if eid not in checks["largest_x_E"]:
                    ref.fault(f"{run}: largest_x_E lacks {eid}")
        if isinstance(checks.get("largest_y"), dict):
            for rid in fam.routes(run):
                if rid not in checks["largest_y"]:
                    ref.fault(f"{run}: largest_y lacks {rid}")
        elif "largest_y" in checks:
            ref.fault(f"{run}: largest_y is not an object")


def _read_series(ref, fam, run, name, s, e, q18):
    where = f"{run}: {name}"
    if not isinstance(e, dict):
        ref.fault(f"{where}: not an object")
        return None
    for k in ("class", "value", "accuracy", "scale", "status"):
        if k not in e:
            ref.fault(f"{where}: lacks {k}")
            return None
    cl, val, acc = e["class"], e["value"], e["accuracy"]
    if not all(isinstance(x, list) and len(x) == fam.n_out for x in (cl, val, acc)):
        ref.fault(f"{where}: class, value and accuracy are not lists of {fam.n_out}")
        return None
    if e["status"] != s.status:
        ref.fault(f"{where}: status {e['status']!r}, not {s.status!r} (READOUTS.md section 5)")
    if not is_real(e["scale"]) or e["scale"] < 0.0:
        ref.fault(f"{where}: scale is not a real >= 0")
    mask = fam.constant_mask(s, run, q18)
    for i in range(fam.n_out):
        c = cl[i]
        if c == "spread":
            ref.fault(f"{where} at {fam.times[i]} s: a spread entry")
            continue
        if c not in ("constant", "stepped"):
            ref.fault(f"{where} at {fam.times[i]} s: class {c!r}")
            continue
        want = mask[i]
        if want is None:
            ref.held.append(f"{where} at {fam.times[i]} s: its class rests on Q18 (the reference says {c})")
        elif (c == "constant") != want:
            ref.fault(f"{where} at {fam.times[i]} s: class {c}, but SPEC.md section 8 makes it "
                      f"{'constant' if want else 'stepped'}")
        if c == "constant":
            if not (is_real(val[i]) and bits(val[i]) == 0):
                ref.fault(f"{where} at {fam.times[i]} s: a constant entry whose value is not +0.0")
            if acc[i] is not None:
                ref.fault(f"{where} at {fam.times[i]} s: a constant entry whose accuracy is not null")
        else:
            if not is_real(val[i]):
                ref.fault(f"{where} at {fam.times[i]} s: a stepped value that is not a real")
            if not is_real(acc[i]) or acc[i] < 0.0:
                ref.fault(f"{where} at {fam.times[i]} s: a stepped accuracy that is not a real >= 0")
            elif s.status == "judged" and is_real(e["scale"]) and acc[i] > ACCURACY_FACTOR * e["scale"]:
                ref.fault(f"{where} at {fam.times[i]} s: accuracy {acc[i]!r} above 1e-11 of its scale")
    return {"class": cl, "value": np.asarray([v if is_number(v) else math.nan for v in val], dtype=np.float64),
            "accuracy": acc, "scale": e["scale"], "status": e["status"]}


def scale_formula(fam, run, name, s, values):
    """READOUTS.md section 4's scale of series `s`, formed on `values` (name -> array) of one run."""
    rule = s.scale
    if rule[0] == "max_abs":
        return float(np.max(np.abs(values[name])))
    if rule[0] == "max_abs_of":
        return float(np.max(np.abs(values[rule[1]])))
    if rule[0] == "heat":
        heats = [n for n, x in fam.published(run).items() if x.kind == "heat" and n in values]
        tot = np.zeros(fam.n_out)
        for n in heats:
            tot = tot + np.abs(values[n])
        return float(np.max(tot))
    if rule[0] == "G":
        heat_s = scale_formula(fam, run, None, type(s)(name="", kind="heat", scale=("heat",)), values)
        RT = fam.constants["RT_kJ_per_mol"]
        c0 = fam.constants["standard_concentration_mM"]
        sp = fam.block["species"]
        rows_term = np.zeros(fam.n_out)
        for q, rows in fam.published_rows(run).items():
            V = fam.places[q]["volume_pL"]
            for row in rows:
                n = values[f"n_{row}@{q}"]
                mu = sp[row].get("standard_mu_RT", 0.0)
                rows_term = rows_term + n * RT * (abs(mu) + np.abs(np.log(n / (V * c0))) + 1.0)
        chain_term = np.zeros(fam.n_out)
        for ch, v in fam.chains.items():
            W = values[f"W@{ch}"]
            H = values[f"H@{v['release']['id']}"]
            chain_term = chain_term + RT * abs(fam.residue_mu(ch)) * (W + v["residues"] * H)
        return heat_s + float(np.max(rows_term)) + float(np.max(chain_term))
    raise ValueError(f"no scale rule for {name}")


def _check_scale(ref, fam, run, name, s, parsed, scale_tolerance):
    own = {n: x["value"] for n, x in parsed["series"].items()}
    if run == "D rate0" and fam.zero_rate:
        # D rate0 is physically D: a heat's scale sums over the run's heat classes, D's among them
        main = [n for n, v in fam.runs.items() if v["role"] == "judged" and n != run]
        if main and main[0] in ref.runs:
            own = dict({n: x["value"] for n, x in ref.runs[main[0]]["series"].items()}, **own)
    try:
        want = scale_formula(fam, run, name, s, own)
    except KeyError as exc:
        ref.fault(f"{run}: {name}: its scale reads a series the file lacks ({exc.args[0]})")
        return
    got = parsed["series"][name]["scale"]
    if not is_real(got):
        return
    _scale_departure(ref, f"{run}: {name}", name, run, got, want, scale_tolerance)


def _scale_departure(ref, where, name, run, got, want, scale_tolerance=SCALE_TOLERANCE):
    """Amendment 1, item 4: a stated scale within 1e-12 relative of READOUTS.md section 4's formula, formed
    from the published doubles; where the formed scale is zero, the stated one exactly +0.0."""
    if want == 0.0:
        if not (is_real(got) and bits(got) == 0):
            ref.scale_departures.append((run, name, got, want, math.inf))
            ref.fault(f"{where}: scale {got!r}, where the formed scale is zero and the stated one must be 0.0")
        return
    dep = abs(got - want) / abs(want)
    if dep != 0.0:
        ref.scale_departures.append((run, name, got, want, dep))
    if dep > scale_tolerance:
        ref.fault(f"{where}: scale {got!r} departs from the formula's {want!r} by {dep:.3e} relative "
                  f"(above 1e-12)")


def _entry_value(ref, where, e, constant):
    if not isinstance(e, dict) or any(k not in e for k in ("class", "value", "accuracy")):
        ref.fault(f"{where}: not an entry with class, value and accuracy")
        return None
    want = "constant" if constant else "stepped"
    if e["class"] != want:
        ref.fault(f"{where}: class {e['class']!r}, but SPEC.md section 8 makes it {want}")
    if e["class"] == "constant":
        if not (is_real(e["value"]) and bits(e["value"]) == 0) or e["accuracy"] is not None:
            ref.fault(f"{where}: a constant entry that is not +0.0 with a null accuracy")
    elif e["class"] == "stepped":
        if not is_real(e["value"]) or not is_real(e["accuracy"]) or e["accuracy"] < 0.0:
            ref.fault(f"{where}: a stepped entry without a real value and accuracy")
    return e


def _read_survival(ref, fam, run, entries, parsed, scale_tolerance=None):
    if not isinstance(entries, list):
        ref.fault(f"{run}: survival is not a list")
        return
    seen = {}
    for e in entries:
        if not isinstance(e, dict):
            ref.fault(f"{run}: a survival entry is not an object")
            continue
        key = (e.get("cohort"), e.get("ts_s"))
        if key in seen:
            ref.fault(f"{run}: survival entry {key} appears twice")
        seen[key] = e
    for c in fam.cohorts:
        for ts in c["ts_s"]:
            where = f"{run}: survival {c['name']} at {ts} s"
            e = seen.get((c["name"], ts))
            if e is None:
                ref.fault(f"{where} is missing")
                continue
            for k in ("t2_s", "alive_t2", "alive_ts", "ratio", "scale"):
                if k not in e:
                    ref.fault(f"{where}: lacks {k}")
            if any(k not in e for k in ("t2_s", "alive_t2", "alive_ts", "ratio", "scale")):
                continue
            if e["t2_s"] != c["t2_s"]:
                ref.fault(f"{where}: t2_s {e['t2_s']!r} is not the cohort's")
            k2 = fam.cohort_constant(c, c["t2_s"], run)
            ks = fam.cohort_constant(c, ts, run)
            a2 = _entry_value(ref, where + " alive_t2", e["alive_t2"], k2)
            as_ = _entry_value(ref, where + " alive_ts", e["alive_ts"], ks)
            if k2:
                if e["ratio"] is not None:
                    ref.fault(f"{where}: the ratio is not null where the count at t2 is constant")
                ratio = None
            else:
                ratio = _entry_value(ref, where + " ratio", e["ratio"], ks)
            if not is_real(e["scale"]) or e["scale"] < 0.0:
                ref.fault(f"{where}: scale is not a real >= 0")
            else:
                for label, x, sc in (("alive_t2", a2, e["scale"]), ("alive_ts", as_, e["scale"]),
                                     ("ratio", ratio, 1.0)):
                    if x and x.get("class") == "stepped" and is_real(x.get("accuracy")):
                        if x["accuracy"] > ACCURACY_FACTOR * sc:
                            ref.fault(f"{where}: {label} accuracy above 1e-11 of its scale")
                # The count's scale: max over outputs of its row's amount summed over its places
                want = _survival_scale(fam, c, parsed)
                if want is not None:
                    _scale_departure(ref, where, f"survival {c['name']}", run, e["scale"], want, scale_tolerance)
            parsed["survival"][(c["name"], ts)] = {"alive_t2": a2, "alive_ts": as_, "ratio": ratio,
                                                   "scale": e["scale"], "t2_constant": k2, "ts_constant": ks}


def _survival_scale(fam, cohort, parsed):
    names = [f"n_{cohort['row']}@{q}" for q in cohort["places"]]
    if not all(n in parsed["series"] for n in names):
        return None
    tot = None
    for n in names:
        v = parsed["series"][n]["value"]
        tot = v.copy() if tot is None else tot + v
    return float(np.max(tot))


def _route2_scale(fam, cohort, parsed):
    rel = fam.release_of[cohort["chain"]]
    name = f"int_Q@{rel}/{cohort['fate']}/g{cohort['generation']}"
    if name not in parsed["series"]:
        name = f"int_Q@{rel}/{cohort['fate']}"
    if name not in parsed["series"]:
        return None
    return float(np.max(np.abs(parsed["series"][name]["value"])))


def _read_route2(ref, fam, run, entries, parsed, scale_tolerance=None):
    if not isinstance(entries, list):
        ref.fault(f"{run}: route2 is not a list")
        return
    seen = {}
    for e in entries:
        if not isinstance(e, dict):
            ref.fault(f"{run}: a route2 entry is not an object")
            continue
        key = (e.get("cohort"), e.get("ts_s"), e.get("place"))
        if key in seen:
            ref.fault(f"{run}: route2 entry {key} appears twice")
        seen[key] = e
    for c in fam.cohorts:
        want_scale = _route2_scale(fam, c, parsed)
        for ts in c["ts_s"]:
            for q in list(c["places"]) + ["total"]:
                where = f"{run}: route2 {c['name']} at {ts} s, {q}"
                e = seen.get((c["name"], ts, q))
                if e is None:
                    ref.fault(f"{where} is missing")
                    continue
                const = fam.cohort_constant(c, ts, run)
                x = _entry_value(ref, where, e, const)
                if "scale" not in e or not is_real(e["scale"]) or e["scale"] < 0.0:
                    ref.fault(f"{where}: scale is not a real >= 0")
                    continue
                if x and x.get("class") == "stepped" and is_real(x.get("accuracy")):
                    if x["accuracy"] > ACCURACY_FACTOR * e["scale"]:
                        ref.fault(f"{where}: accuracy above 1e-11 of its scale")
                if want_scale is not None:
                    _scale_departure(ref, where, f"route2 {c['name']}", run, e["scale"], want_scale, scale_tolerance)
                parsed["route2"][(c["name"], ts, q)] = {"entry": x, "scale": e["scale"], "constant": const}


def _has_stepped(fam, plant, quantity, q18=True):
    """Whether a plant's quantity has a stepped entry in the honest model (SPEC.md section 8)."""
    run = fam.reference_run(plantdefs.PLANTS[plant]["must"])
    if quantity.startswith("route2/"):
        cohort, place = quantity[len("route2/"):].rsplit("@", 1)
        c = next(x for x in fam.cohorts if x["name"] == cohort)
        main = [n for n, v in fam.runs.items() if v["role"] == "judged" and n != "D rate0"][0]
        return any(not fam.cohort_constant(c, ts, main) for ts in c["ts_s"])
    if quantity.startswith("survival_ratio/"):
        c = next(x for x in fam.cohorts if x["name"] == quantity[len("survival_ratio/"):])
        main = [n for n, v in fam.runs.items() if v["role"] == "judged" and n != "D rate0"][0]
        if fam.cohort_constant(c, c["t2_s"], main):
            return False
        return any(not fam.cohort_constant(c, ts, main) for ts in c["ts_s"])
    pub = fam.published(run)
    s = pub.get(quantity)
    if s is None:
        return None
    from evaluate import class_run
    return any(m is False for m in fam.constant_mask(s, class_run(fam, run, s), q18))


def _every_output(fam, plant):
    """Amendment 1, item 8: the quantities whose distance is taken over every output: Pd1's C1 quantities and
    Pa2's E3 labels."""
    if plant in ("Pd1", "Pa2"):
        return set(plantdefs.named_readouts(fam, plant, plantdefs.PLANTS[plant]["must"]))
    return set()


def _read_plants(ref, fam, plants):
    if not isinstance(plants, list):
        ref.fault("plants is not a list")
        return
    for e in plants:
        if not isinstance(e, dict) or any(k not in e for k in PLANT_KEYS):
            ref.fault(f"a plant entry lacks one of {PLANT_KEYS}")
            continue
        where = f"plant {e['plant']} {e['quantity']}"
        key = (e["plant"], e["quantity"])
        if key in ref.plants:
            ref.fault(f"plant entry {key} appears twice")
        ref.plants[key] = e
        over = e["distance_over"]
        if over not in DISTANCE_OVER:
            ref.fault(f"{where}: distance_over {over!r} is not one of {list(DISTANCE_OVER)}")
            continue
        if not is_real(e["scale"]) or e["scale"] < 0.0:
            ref.fault(f"{where}: scale is not a real >= 0")
            continue
        zero_scale = bits(e["scale"]) == 0
        route2 = str(e["quantity"]).startswith("route2/")
        if over == "no stepped entry":
            if any(e[k] is not None for k in ("time_s", "honest", "planted")):
                ref.fault(f"{where}: a no-stepped-entry quantity with a non-null time_s, honest or planted")
            rd = e["relative_distance"]
            if not ((is_real(rd) and bits(rd) == 0) or (rd is None and zero_scale)):
                ref.fault(f"{where}: a no-stepped-entry quantity whose relative_distance is not 0.0")
            if route2 and e.get("grid_error") is not None:
                ref.fault(f"{where}: a no-stepped-entry route-2 quantity with a non-null grid_error")
        else:
            if not all(is_real(e[k]) for k in ("time_s", "honest", "planted")):
                ref.fault(f"{where}: time_s, honest and planted are not reals")
            rd = e["relative_distance"]
            if rd is None:
                if not zero_scale:
                    ref.fault(f"{where}: a null relative_distance with a scale other than 0.0 (amendment 1, "
                              f"item 8)")
            elif not is_real(rd):
                ref.fault(f"{where}: relative_distance is not a real")
            if route2 and not is_real(e.get("grid_error")):
                ref.fault(f"{where}: no real grid_error (reading 1, item 2)")
        # distance_over against the classes
        if e["plant"] in plantdefs.PLANTS and plantdefs.PLANTS[e["plant"]]["family"] == fam.name:
            every = _every_output(fam, e["plant"])
            stepped = _has_stepped(fam, e["plant"], e["quantity"])
            if e["quantity"] in every:
                if over != "every output":
                    ref.fault(f"{where}: distance_over {over!r}, not every output (amendment 1, item 8)")
            elif over == "every output" and e["plant"] not in ("Pd1", "Pa2"):
                ref.fault(f"{where}: distance_over every output, where its distance is over stepped entries")
            elif stepped is not None and over != "every output":
                want = "stepped entries" if stepped else "no stepped entry"
                if over != want:
                    ref.fault(f"{where}: distance_over {over!r}, but SPEC.md section 8 gives it {want}")
    for plant in plantdefs.SIZED:
        if plantdefs.PLANTS[plant]["family"] != fam.name:
            continue
        for q in plantdefs.sized_quantities(fam, plant):
            if (plant, q) not in ref.plants:
                ref.fault(f"plant {plant}: no entry for {q} (reading 1, item 2: every quantity is listed)")


def planted_distance(ref, plant, quantity):
    """|planted - honest| of a (plant, quantity) entry, over its stepped entries for a C2-named quantity
    (amendment 1, item 8); None where the file has none, or where the quantity has no stepped entry, which
    sizes nothing and catches nothing."""
    e = ref.plants.get((plant, quantity))
    if e is None or e.get("distance_over") == "no stepped entry" or e.get("planted") is None:
        return None
    return abs(e["planted"] - e["honest"])
