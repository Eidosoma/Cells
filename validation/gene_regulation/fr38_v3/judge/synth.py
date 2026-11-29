"""Invented data for the judge's self-tests (CRITERIA.md section 8: invented data only).

`invented_inputs` keeps the registered blocks' structure (their IDs and shapes) and invents every number that
the self-tests read: shorter grids, other windows, event time, checkpoint, samples and rates. The builders
then write a well-formed reference and well-formed table entries for every role, which each self-test
perturbs in one place. No value here is an engine's or a reference's.
"""

import copy
import hashlib
import json
import math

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


def synth_reference(fam, inputs_bytes, value=stepped_value):
    """A reference file for family `fam` that C0 accepts (apart from held items)."""
    runs = {}
    all_vals = {}
    for run in reference_runs(fam):
        series = {}
        pub = fam.published(run)
        if run == "D rate0" and fam.zero_rate:
            pub = {n: s for n, s in pub.items() if s.attrs.get("route") in fam.zero_rate}
        vals = {}
        for name, s in pub.items():
            mask = fam.constant_mask(s, run)
            cl, v, a = [], [], []
            for i, m in enumerate(mask):
                const = m is True
                cl.append("constant" if const else "stepped")
                v.append(0.0 if const else value(name, i))
                a.append(None if const else 0.0)
            series[name] = {"class": cl, "value": v, "accuracy": a, "status": s.status}
            vals[name] = np.asarray(v)
        all_vals[run] = vals
        formed = vals
        if run == "D rate0" and fam.zero_rate:
            main = [n for n, v in fam.runs.items() if v["role"] == "judged" and n != run][0]
            formed = dict(all_vals[main], **vals)
        for name, s in pub.items():
            series[name]["scale"] = scale_formula(fam, run, name, s, formed)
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
    from reference import _every_output, _has_stepped
    for p in plantdefs.SIZED:
        if plantdefs.PLANTS[p]["family"] != fam.name:
            continue
        refrun = fam.reference_run(plantdefs.PLANTS[p]["must"])
        every = _every_output(fam, p)
        for q in plantdefs.sized_quantities(fam, p):
            if q.startswith("route2/"):
                cohort, place = q[len("route2/"):].rsplit("@", 1)
                main = [n for n, v in fam.runs.items() if v["role"] == "judged" and n != "D rate0"][0]
                scale = next(x["scale"] for x in runs[main]["route2"] if x["cohort"] == cohort)
            elif q.startswith("survival_ratio/"):
                scale = 1.0
            else:
                run_q = refrun if q in runs.get(refrun, {}).get("series", {}) else \
                    [n for n, v in fam.runs.items() if v["role"] == "judged" and n != "D rate0"][0]
                scale = runs[run_q]["series"][q]["scale"]
            over = "every output" if q in every else (
                "stepped entries" if _has_stepped(fam, p, q) else "no stepped entry")
            if over == "no stepped entry":
                e = {"time_s": None, "honest": None, "planted": None,
                     "relative_distance": None if scale == 0.0 else 0.0}
            else:
                e = {"time_s": fam.times[-1], "honest": 0.0, "planted": 1.0,
                     "relative_distance": None if scale == 0.0 else 1.0 / scale}
            e.update({"plant": p, "run": plantdefs.PLANTS[p]["must"], "quantity": q, "scale": scale,
                      "distance_over": over})
            if q.startswith("route2/"):
                e["grid_error"] = None if over == "no stepped entry" else 0.0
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
        mask = fam.constant_mask(s, class_run(fam, refrun, s))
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
    echo, _ = expected_echo(fam, run, key if key in PARTS else None, step)
    kind = r.get("plant_kind")
    src = dict(SOURCE)
    src["snapshot_patch_sha256"] = hashlib.sha256(b"").hexdigest()
    ec = None if r["energy_check"] is None else {"id": r["energy_check"]["id"], "cap": r["energy_check"]["cap"],
                                                "other": {}}
    return {"status": "completed", "run": run, "role": r["role"], "step_s": step,
            "steps": int(round(fam.horizon / step)), "t": list(grid), "series": series,
            "events": [{"kind": "replacement", "time_s": e["time_s"], "slot": e["slot"], "template": e["template"],
                        "generation": e["generation"]} for e in fam.block["replacements"]],
            "inputs": echo, "definition": {}, "execution": copy.deepcopy(execution_keys(fam)),
            "energy_check": ec, "checks": {"x": 1.0},
            "restart": ({"time_s": fam.block["restart"]["checkpoint_s"],
                         "step_index": int(round(fam.block["restart"]["checkpoint_s"] / step)),
                         "through": "snapshot files"} if key == "part 2" else None),
            "host_patch": ({"id": run, "target": "invented", "change": "invented"}
                           if kind == "in-process patch" else None),
            "refusal": None, "source": src, "record": f"records/{run}-{key}.json",
            "record_sha256": hashlib.sha256(f"{run}{key}".encode()).hexdigest()}


def rest_world(fam, run, transit=0.0, share=0.0):
    """A world at rest that satisfies every C4 identity: every counter 0, every row and hold at its start. At a
    replaced cell, after the event, the rows are the template's starts, the hold has emptied into rem_H, the
    records hold the pre-event amounts, and the supplied rows carry the base label. `transit` puts that many
    residues in transit on a replaced slot's chain before the event (drawn from N, releasing Pi), removed into
    rem_W at it. `share` puts that share of each cohort's row at its producer's cell into the cohort's label
    once its window opens, so that every survival count is defined."""
    n = fam.n_out
    T = np.asarray(fam.times)
    labelled = fam.runs[run]["labelled"]
    S = {name: np.zeros(n) for name in fam.table_series(run, labelled=labelled)}
    starts = fam.block["starts"]
    for q in fam.places:
        for row in fam.rows_at[q]:
            S[f"n_{row}@{q}"] = np.full(n, starts[q][row]["fmol"])
    for ch, v in fam.chains.items():
        rel, cell = v["release"]["id"], v["cell"]
        H0 = v["release"]["initial_copies"] * fam.copy_fmol
        H = np.full(n, H0)
        te = fam.te(cell)
        if te is not None:
            H[T > te] = 0.0
            S[f"rem_H@{rel}"][T > te] = H0
            if transit > 0.0:
                r = v["residues"] // v["stages"]
                live = (T > 0) & (T <= te)
                S[f"W@{ch}"][live] = transit
                S[f"int_S@{ch}"][T > 0] = transit / r
                S[f"int_S@{ch}/g0"][T > 0] = transit / r
                S[f"rem_W@{ch}"][T > te] = transit
                for row, k in v["draws"].items():
                    S[f"n_{row}@{cell}"][live] -= k * transit
                for row, k in v["releases"].items():
                    S[f"n_{row}@{cell}"][live] += k * transit
        S[f"H@{rel}"] = H
        E = H.copy() if v["release"]["machine"] == "held" else np.zeros(n)
        S[f"E@{ch}"] = E
        S[f"F@{v['pool']}"] = fam.pools[v["pool"]]["machines_copies"] * fam.copy_fmol - E
    for cell, ev in fam.event_at.items():
        te = ev["time_s"]
        ie = fam.index_of[te]
        after = T > te
        tmpl = fam.templates[ev["template"]]["starts_fmol"]
        for row in fam.rows_at[cell]:
            pre = float(S[f"n_{row}@{cell}"][ie])
            S[f"replaced_removed_{row}@{cell}"][after] = pre
            S[f"replaced_supplied_{row}@{cell}"][after] = tmpl[row]["fmol"]
            S[f"n_{row}@{cell}"][after] = tmpl[row]["fmol"]
    if labelled:
        for row in fam.labelled_rows:
            for q in fam.places:
                if q in fam.baths:
                    continue
                nq = S[f"n_{row}@{q}"]
                pool = nq.copy()
                te = fam.te(q) if fam.places[q]["kind"] == "cell" else None
                if te is not None:
                    pool[T > te] = 0.0
                    S[f"label_{row}@{q}/{fam.base_label}"][T > te] = nq[T > te]
                for c in fam.cohorts:
                    cell_p = fam.chains[c["chain"]]["cell"]
                    if share and c["row"] == row and q == cell_p and fam.te(q) is None:
                        on = T > fam.windows[c["window"]]["from_s"]
                        lab = share * nq
                        S[f"label_{row}@{q}/{c['label']}"][on] = lab[on]
                        pool[on] = nq[on] - lab[on]
                S[f"label_{row}@{q}/pool0"] = pool
        for cell, ev in fam.event_at.items():
            ie = fam.index_of[ev["time_s"]]
            after = T > ev["time_s"]
            for row in fam.labelled_rows:
                S[f"removed_{row}@{cell}/pool0"][after] = S[f"label_{row}@{cell}/pool0"][ie]
            for ch in fam.chain_at(cell):
                rel = fam.release_of[ch]
                S[f"removed_H@{rel}/{fam.base_label}"][after] = S[f"rem_H@{rel}"][after]
    for name in list(S):
        if name.startswith("int_E@"):
            rest = name[len("int_E@"):]
            e, _, g = rest.partition("/")
            sfx = f"/{g}" if g else ""
            S[name] = S[f"int_E_fwd@{e}{sfx}"] - S[f"int_E_bwd@{e}{sfx}"]
    return S


def entry_with(fam, run, key, series, retry=False):
    """A well-formed entry of `run` carrying `series` (name -> array over the family's grid)."""
    e = synth_entry(fam, run, key, retry)
    grid, _ = entry_grid(fam, run, key, retry)
    idx = [fam.index_of[t] for t in grid]
    e["series"] = {name: [float(series[name][i]) for i in idx] for name in e["series"]}
    return e


def mirror_reference(fam, inputs_bytes, values):
    """A reference whose every stepped value is the engine's at h: values[run] maps a reference run to its
    series (name -> array). Survival and route 2 are the judge's own forms on those series."""
    from criteria import route2_form, survival_counts
    doc = synth_reference(fam, inputs_bytes)
    owns = {}
    for run, entry in doc["runs"].items():
        vals = values[run]
        own = {}
        for name, s in entry["series"].items():
            v = vals[name]
            s["value"] = [0.0 if c == "constant" else float(v[i]) for i, c in enumerate(s["class"])]
            own[name] = np.asarray(s["value"])
        pub = fam.published(run)
        owns[run] = own
        formed = own
        if run == "D rate0" and fam.zero_rate:
            main = [n for n, v in fam.runs.items() if v["role"] == "judged" and n != run][0]
            formed = dict(owns[main], **own)
        for name, s in entry["series"].items():
            s["scale"] = scale_formula(fam, run, name, pub[name], formed)
        for e in entry["survival"] + entry["route2"]:
            c = next(x for x in fam.cohorts if x["name"] == e["cohort"])
            if "place" in e:
                rel = fam.release_of[c["chain"]]
                an = f"int_Q@{rel}/{c['fate']}/g{c['generation']}"
                an = an if an in own else f"int_Q@{rel}/{c['fate']}"
                e["scale"] = float(np.max(np.abs(own[an])))
            else:
                tot = None
                for q in c["places"]:
                    tot = own[f"n_{c['row']}@{q}"].copy() if tot is None else tot + own[f"n_{c['row']}@{q}"]
                e["scale"] = float(np.max(tot))
        for e in entry["survival"]:
            c = next(x for x in fam.cohorts if x["name"] == e["cohort"])
            idx = [fam.index_of[c["t2_s"]], fam.index_of[e["ts_s"]]]
            a2, as_ = survival_counts(vals, c["places"], c["label"], c["row"], idx)
            if e["alive_t2"]["class"] == "stepped":
                e["alive_t2"]["value"] = a2
            if e["alive_ts"]["class"] == "stepped":
                e["alive_ts"]["value"] = as_
            if e["ratio"] is not None and e["ratio"]["class"] == "stepped":
                e["ratio"]["value"] = as_ / a2
        forms = {c["name"]: route2_form(fam, c, vals, run) for c in fam.cohorts} if entry["route2"] else {}
        for e in entry["route2"]:
            if e["class"] == "stepped":
                e["value"] = float(forms[e["cohort"]][e["ts_s"]][e["place"]])
    return doc


def execution_keys(fam):
    """Invented execution keys of E1's form (amendment 1, item 1), less dt and energy_check."""
    S = math.ceil(fam.horizon / 0.25)
    return {"capacity": 64, "extracellular_capacity": 8, "membrane_capacity": 8, "edge_capacity": 8,
            "face_capacity": 8, "channel_capacity": 8, "max_steps": S + 8, "max_trace_bytes": 2 ** 40,
            "jit": True, "backend": "invented", "precision": "float64", "solver": "invented",
            "field_solver": "invented", "material_balance_atol_fmol": {"R": 1e-18, "N": 1e-15}}


def execution_note(fams, W=1000):
    """An invented EXECUTION-KEYS note for families `fams` (name -> Family)."""
    return {"kind": "cells.fr38_v3.execution_keys@1", "date": "2026-11-29", "filed_by": "selftest",
            "engine_revision": "0" * 40,
            "families": {f: {"execution": execution_keys(x), "W": W} for f, x in fams.items()}}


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
