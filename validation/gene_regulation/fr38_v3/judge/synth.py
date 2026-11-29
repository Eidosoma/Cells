"""Invented data for the judge's self-tests (CRITERIA.md section 8: invented data only).

`invented_inputs` keeps the registered blocks' structure (their IDs and shapes) and invents every number that
the self-tests read: shorter grids, other windows, event time, checkpoint, samples and rates. The builders
then write a well-formed reference and well-formed table entries for every role, which each self-test
perturbs in one place. No value here is an engine's or a reference's.
"""

import copy
import hashlib
import json

import numpy as np

import plantdefs
from model import Family
from reference import CHECKS, reference_runs, scale_formula
from table import PARTS, entry_grid, expected_echo

# Invented timings, per family: output step, horizon, windows, event, checkpoint, samples
TIMING = {
    "A": {"every": 60.0, "horizon": 1200.0, "windows": {"w1": (120.0, 360.0), "w2": (720.0, 960.0)},
          "event": 600.0, "checkpoint": 960.0,
          "samples": {"w1": (360.0, [480.0, 600.0, 840.0, 1080.0]), "w2": (960.0, [1080.0, 1200.0])}},
    "C": {"every": 30.0, "horizon": 1080.0, "windows": {"win": (180.0, 360.0)},
          "samples": {"win": (360.0, [540.0, 720.0, 900.0, 1080.0])}},
    "D": {"every": 30.0, "horizon": 960.0, "windows": {"win": (240.0, 420.0)},
          "samples": {"win": (420.0, [600.0, 780.0, 960.0])}},
}
RATE_FACTOR = 10.0


def invented_inputs(registered):
    """An inputs file in inputs.json's schema, with invented numbers (see TIMING)."""
    inp = copy.deepcopy(registered)
    for f, tm in TIMING.items():
        b = inp["families"][f]
        g = b["grid"]
        g["output_every_s"] = tm["every"]
        g["horizon_s"] = tm["horizon"]
        g["outputs"] = int(tm["horizon"] / tm["every"]) + 1
        for w, (a, z) in tm["windows"].items():
            b["windows"][w] = {"from_s": a, "to_s": z}
        for w, (t2, ts) in tm["samples"].items():
            b["samples"][w] = {"t2_s": t2, "ts_s": list(ts)}
        for c in b["cohorts"]:
            t2, ts = tm["samples"][c["window"]]
            c["t2_s"], c["ts_s"] = t2, list(ts)
        for r in b["replacements"]:
            r["time_s"] = tm["event"]
        if b.get("restart"):
            b["restart"]["checkpoint_s"] = tm["checkpoint"]
        for blk in ("degradations", "outside_degradations"):
            for r in b[blk].values():
                r["k_per_s"]["value"] *= RATE_FACTOR
        for e in b["exports"].values():
            e["k_E_per_s"]["value"] *= RATE_FACTOR
        for t in b["templates"].values():
            for rid, v in t["rates"].items():
                if rid in b["degradations"] or rid in b["exports"]:
                    v["value"] *= RATE_FACTOR
    for r in inp["runs"]:
        ch = r.get("change")
        if isinstance(ch, dict) and "schedule" in ch:
            tm = TIMING[r["family"]]
            mapping = {0.0: 0.0}
            reg = registered["families"][r["family"]]
            for w, (a, z) in tm["windows"].items():
                mapping[reg["windows"][w]["from_s"]] = a
                mapping[reg["windows"][w]["to_s"]] = z
            for x in ch["schedule"]:
                x["time"] = mapping[x["time"]]
    return inp


def dumps(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode()


# ---------------------------------------------------------------------- a reference
def stepped_value(name, i):
    return 1.0


def synth_reference(fam, inputs_bytes, value=stepped_value, q18_class="constant"):
    """A reference file for family `fam` that C0 accepts (apart from held items)."""
    runs = {}
    for run in reference_runs(fam):
        series = {}
        pub = fam.published(run)
        if run == "D rate0" and fam.zero_rate:
            pub = {n: s for n, s in pub.items() if s.attrs.get("route") in fam.zero_rate}
        vals = {}
        for name, s in pub.items():
            mask = fam.constant_mask(s, run, None)
            cl, v, a = [], [], []
            for i, m in enumerate(mask):
                const = (m is True) or (m is None and q18_class == "constant")
                cl.append("constant" if const else "stepped")
                v.append(0.0 if const else value(name, i))
                a.append(None if const else 0.0)
            series[name] = {"class": cl, "value": v, "accuracy": a, "status": s.status}
            vals[name] = np.asarray(v)
        for name, s in pub.items():
            series[name]["scale"] = 0.0 if run == "D rate0" else scale_formula(fam, run, name, s, vals)
        surv, r2 = [], []
        if not (run == "D rate0" and fam.zero_rate):
            for c in fam.cohorts:
                tot = None
                for q in c["places"]:
                    x = vals[f"n_{c['row']}@{q}"]
                    tot = x.copy() if tot is None else tot + x
                sscale = float(np.max(tot))
                rel = fam.release_of[c["chain"]]
                an = f"int_Q@{rel}/{c['fate']}/g{c['generation']}"
                if an not in vals:
                    an = f"int_Q@{rel}/{c['fate']}"
                rscale = float(np.max(np.abs(vals[an])))
                k2 = fam.cohort_constant(c, c["t2_s"], run)
                for ts in c["ts_s"]:
                    ks = fam.cohort_constant(c, ts, run)
                    e2 = {"class": "constant", "value": 0.0, "accuracy": None} if k2 else \
                        {"class": "stepped", "value": 1.0, "accuracy": 0.0}
                    es = {"class": "constant", "value": 0.0, "accuracy": None} if ks else \
                        {"class": "stepped", "value": 1.0, "accuracy": 0.0}
                    if k2:
                        ratio = None
                    elif ks:
                        ratio = {"class": "constant", "value": 0.0, "accuracy": None}
                    else:
                        ratio = {"class": "stepped", "value": 1.0, "accuracy": 0.0}
                    surv.append({"cohort": c["name"], "t2_s": c["t2_s"], "ts_s": ts, "alive_t2": e2,
                                 "alive_ts": es, "ratio": ratio, "scale": sscale})
                    for q in list(c["places"]) + ["total"]:
                        if ks:
                            ent = {"class": "constant", "value": 0.0, "accuracy": None}
                        else:
                            ent = {"class": "stepped", "value": 1.0, "accuracy": 0.0}
                        ent.update({"cohort": c["name"], "ts_s": ts, "place": q, "scale": rscale})
                        r2.append(ent)
        checks = {n: 0.0 for n in CHECKS[fam.name]}
        if "largest_x_E" in checks:
            checks["largest_x_E"] = {e: -2.0 for e in fam.exports}
        checks["largest_y"] = {r: -2.0 for r in fam.routes(run)}
        runs[run] = {"series": series, "survival": surv, "route2": r2, "checks": checks}
    plants = []
    for p in plantdefs.SIZED:
        if plantdefs.PLANTS[p]["family"] != fam.name:
            continue
        for q in plantdefs.sized_quantities(fam, p):
            e = {"plant": p, "run": plantdefs.PLANTS[p]["must"], "quantity": q, "time_s": fam.times[-1],
                 "honest": 0.0, "planted": 1.0, "relative_distance": 1.0, "scale": 1.0}
            if q.startswith("route2/"):
                e["grid_error"] = 0.0
            plants.append(e)
    return {"kind": "cells.fr38_v3.reference@1", "family": fam.name, "inputs": copy.deepcopy(fam.block),
            "inputs_sha256": hashlib.sha256(inputs_bytes).hexdigest(),
            "units": {"amount": "fmol", "energy": "pJ", "time": "s", "volume": "pL",
                      "copy_fmol": fam.constants["copy_fmol"]},
            "times_s": list(fam.times), "runs": runs, "plants": plants,
            "method": {"primary": "invented", "second": "invented", "tolerances": "invented", "safety_factor": 2.0,
                       "largest_difference_between_methods": {}, "run_time_s": "out/run_times.json"},
            "provenance": {"revision": "invented", "dirty_paths": [], "writer_version": "selftest",
                           "python": "3", "numpy": "2", "scipy": "1", "mpmath": "not used",
                           "sha256_of_this_file_excluded": True}}


# ---------------------------------------------------------------------- a table entry
SOURCE = {"engine_revision": "0" * 40, "checkout_dirty": False, "snapshot": "invented", "python": "3.13",
          "numpy": "2", "scipy": "1", "jax": "0", "blas_threads": 1, "machine": "invented"}


def synth_entry(fam, run, key, retry=False, value=1.0):
    r = fam.runs[run]
    grid, step = entry_grid(fam, run, key, retry)
    refrun = fam.reference_run(run)
    from evaluate import class_run
    labelled = r["labelled"]
    series = {}
    for name, s in fam.table_series(run, labelled=labelled).items():
        mask = fam.constant_mask(s, class_run(fam, refrun, s), None)
        off = fam.index_of[grid[0]]
        vals = []
        for i in range(len(grid)):
            m = mask[off + i]
            vals.append(0.0 if (m is True or m is None) else value)
        series[name] = vals
    for name in list(series):
        if name.startswith("int_E@"):
            rest = name[len("int_E@"):]
            e, _, g = rest.partition("/")
            sfx = f"/{g}" if g else ""
            series[f"int_E_fwd@{e}{sfx}"] = list(series[f"int_E_fwd@{e}{sfx}"])
            series[name] = [a - b for a, b in zip(series[f"int_E_fwd@{e}{sfx}"], series[f"int_E_bwd@{e}{sfx}"])]
    echo, held = expected_echo(fam, run, key if key in PARTS else None)
    echo["step_s"] = step
    if held:
        ch = r["change"]
        echo["labels"]["schedules"] = {ch["source_entry"]["source"]: copy.deepcopy(ch["schedule"])}
    kind = r.get("plant_kind")
    src = dict(SOURCE)
    src["snapshot_patch_sha256"] = hashlib.sha256(b"").hexdigest()
    ec = None if r["energy_check"] is None else {"id": r["energy_check"]["id"], "cap": r["energy_check"]["cap"],
                                                "other": {}}
    return {"status": "completed", "run": run, "role": r["role"], "step_s": step,
            "steps": int(round(fam.horizon / step)), "t": list(grid), "series": series,
            "events": [{"kind": "replacement", "time_s": e["time_s"], "slot": e["slot"], "template": e["template"],
                        "generation": e["generation"]} for e in fam.block["replacements"]],
            "inputs": echo, "definition": {}, "energy_check": ec, "checks": {"x": 1.0},
            "restart": ({"time_s": fam.block["restart"]["checkpoint_s"],
                         "step_index": int(round(fam.block["restart"]["checkpoint_s"] / step)),
                         "through": "snapshot files"} if key == "part 2" else None),
            "host_patch": ({"id": run, "target": "invented", "change": "invented"}
                           if kind == "in-process patch" else None),
            "refusal": None, "source": src, "record": f"records/{run}-{key}.json",
            "record_sha256": hashlib.sha256(f"{run}{key}".encode()).hexdigest()}


def synth_table(fam, runs=None, retry=False):
    out = {"kind": "cells.fr38_v3.engine_table@1", "family": fam.name, "runs": {}, "missing": [],
           "units": {"amount": "fmol", "energy": "pJ", "time": "s", "volume": "pL"}}
    for run, r in fam.runs.items():
        if runs is not None and run not in runs:
            continue
        if retry:
            keys = PARTS if r["role"] == "restart" else ("1.0", "0.5", "0.25")
        else:
            keys = r["keys"]
        out["runs"][run] = {k: synth_entry(fam, run, k, retry) for k in keys}
    return out
