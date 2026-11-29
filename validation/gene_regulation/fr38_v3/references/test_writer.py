"""FR-38 v3 code-blind references: the writer's own test (SPEC.md §12; reading 1, item 3).

    python test_writer.py --out out

1. Writes <out>/invented_inputs.json, the invented worlds in inputs.json's schema.
2. Runs the writer on it, which writes reference_invented_A.json, _C.json and _D.json.
3. Checks, on those files and on the invented solutions:
   - every file parses, every series has one entry per output, classes are SPEC.md §8's, and
     every judged stepped entry's accuracy is at most 1e-11 of its scale;
   - each invented world exercises every series kind, every constant rule, a structurally zero
     cohort with its undefined ratio, and one plant entry of each kind sized;
   - its domain holds with room (largest x_E and y below -1);
   - route 2's host form (LAWS.md §9) on the references' own counters agrees with the class
     targets (route 1) within its grid error at every cohort, place and sample;
   - at one place with no export, the form equals the known-rate form, and at K = 0 the
     window's release sum (CRITERIA.md §8, self-test 7).
It prints its results and exits nonzero on any failure; it publishes no number of its own.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

import invented
import refclass
import refmodel
import refread
import refsolve
import write_references

LD = np.longdouble


def dumps_inputs(obj):
    return json.dumps(obj, sort_keys=True, indent=1, allow_nan=False) + "\n"


def check_file(path, fam, inputs_fam):
    ref = json.load(open(path))
    fails = []
    T = len(ref["times_s"])
    struct_runs = {r: refclass.Structure(inputs_fam, run=r) for r in ref["runs"]}
    kinds = set()
    for run, r in ref["runs"].items():
        st = struct_runs[run]
        for name, s in r["series"].items():
            if not (len(s["class"]) == len(s["value"]) == len(s["accuracy"]) == T):
                fails.append(f"{run} {name}: list lengths")
            for it, t in enumerate(ref["times_s"]):
                want = "constant" if st.constant(name, t) else "stepped"
                if s["class"][it] != want:
                    fails.append(f"{run} {name} t={t}: class {s['class'][it]} != {want}")
                if s["class"][it] == "constant":
                    if s["accuracy"][it] is not None or repr(s["value"][it]) != "0.0":
                        fails.append(f"{run} {name} t={t}: constant entry not +0.0 with null accuracy")
                    kinds.add(("constant", _kind(name)))
                else:
                    kinds.add(("stepped", _kind(name)))
                    if s["status"] == "judged" and s["accuracy"][it] > 1e-11 * s["scale"]:
                        fails.append(f"{run} {name} t={t}: accuracy above 1e-11 x scale")
        for sv in r["survival"]:
            if sv["ratio"] is None:
                kinds.add(("survival", "undefined ratio"))
            elif sv["ratio"]["class"] == "constant":
                kinds.add(("survival", "constant ratio"))
            else:
                kinds.add(("survival", "stepped ratio"))
    plants = {p["plant"] for p in ref["plants"]}
    return ref, fails, kinds, plants


def _kind(name):
    for pre in ("label_", "removed_H@", "removed_", "replaced_", "rem_", "int_D_row@", "int_E@",
                "int_E_fwd@", "int_E_bwd@", "int_", "H_tx@", "H_rel@", "H_deg@", "H_exp@", "C@", "W@",
                "E@", "F@", "H@", "n_", "G_"):
        if name.startswith(pre):
            if "/g" in name and pre not in ("label_", "removed_", "removed_H@"):
                return "generation counter"
            return pre
    return name


def route_agreement(inputs, fam):
    """Route 2's form on the references' own counters against the class targets (route 1)."""
    block = inputs["families"][fam]
    w = refmodel.World(block, inputs["constants"], dtype=LD)
    meth, step = write_references.make_method(write_references.METHODS["primary"])
    sol = refsolve.run(w, meth, step)
    ser = refread.series(w, sol)
    ser["_times"] = sol["times"]
    worst = 0.0
    fails = []
    for cohort in block["cohorts"]:
        fine = refread.route2_form(w, ser, cohort, every=1)
        coarse = refread.route2_form(w, ser, cohort, every=2)
        zero = refread.route2_structural_zero(w, ser, cohort)
        for ts in cohort["ts_s"]:
            it = sol["times"].index(float(ts))
            for q in list(cohort["places"]) + ["total"]:
                if q == "total":
                    target = sum((ser[f"label_{cohort['row']}@{p}/{cohort['label']}"][it]
                                  for p in cohort["places"]), LD(0))
                else:
                    target = ser[f"label_{cohort['row']}@{q}/{cohort['label']}"][it]
                form = fine[float(ts)][q]
                g = abs(fine[float(ts)][q] - coarse[float(ts)][q])
                if zero:
                    if form != 0 or target != 0:
                        fails.append(f"{fam} {cohort['name']}@{q} ts={ts}: a structural zero is not 0")
                    continue
                ratio = float(abs(form - target) / g) if g > 0 else (0.0 if form == target else math.inf)
                worst = max(worst, ratio)
                if abs(form - target) > g + LD(1e-14) * abs(target):
                    fails.append(f"{fam} {cohort['name']}@{q} ts={ts}: |form - target| "
                                 f"{float(abs(form - target)):.3e} above g {float(g):.3e}")
    return worst, fails


def known_rate(inputs):
    """At one place with no export the form is the known-rate form; at K = 0 the release sum."""
    block = inputs["families"]["D"]
    w = refmodel.World(block, inputs["constants"], dtype=LD)
    meth, step = write_references.make_method(write_references.METHODS["primary"])
    sol = refsolve.run(w, meth, step)
    ser = refread.series(w, sol)
    ser["_times"] = times = sol["times"]
    fails = []
    for cohort in block["cohorts"]:
        form = refread.route2_form(w, ser, cohort, every=1)
        rid = w.rel_ids[w.chains.index(cohort["chain"])]
        A = ser[f"int_Q@{rid}/{cohort['fate']}"]
        t1, t2 = w.windows[cohort["window"]]
        K = sum((w.rt_k0[k] for k in range(len(w.routes)) if w.rt_row[k] == cohort["row"]), LD(0))
        for ts in cohort["ts_s"]:
            ts = float(ts)
            x = LD(0)
            for i in range(len(times) - 1):
                if times[i] >= t1 and times[i + 1] <= t2:
                    h = LD(times[i + 1] - times[i])
                    dA = A[i + 1] - A[i]
                    if K == 0:
                        x += dA
                    else:
                        x += dA * np.exp(-K * (LD(ts) - LD(times[i + 1]))) * (-np.expm1(-K * h)) / (K * h)
            got = form[ts][cohort["places"][0]]
            if abs(got - x) > LD(1e-15) * max(abs(x), LD(1e-300)):
                fails.append(f"D {cohort['name']} ts={ts}: form {float(got)!r} != known-rate {float(x)!r}")
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--registered", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "..", "spec", "inputs.json"))
    args = ap.parse_args(argv)
    reg = json.load(open(args.registered))
    inv = invented.invented_inputs(reg)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "invented_inputs.json")
    with open(path, "w") as fh:
        fh.write(dumps_inputs(inv))
    rc = write_references.main(["--inputs", path, "--out", args.out, "--invented"])
    fails = [] if rc == 0 else ["the writer reported findings"]
    need_kinds = {"label_", "removed_H@", "removed_", "replaced_", "rem_", "int_D_row@", "int_E@",
                  "int_E_fwd@", "int_E_bwd@", "int_", "H_tx@", "H_rel@", "H_deg@", "H_exp@", "C@", "W@",
                  "E@", "F@", "H@", "n_", "G_", "generation counter"}
    seen = set()
    plants = set()
    survival_kinds = set()
    for fam in "ACD":
        ref, f, kinds, pl = check_file(os.path.join(args.out, f"reference_invented_{fam}.json"), fam,
                                       inv["families"][fam])
        fails += f
        seen |= {k for c, k in kinds if c in ("stepped", "constant")}
        survival_kinds |= {k for c, k in kinds if c == "survival"}
        plants |= pl
        for run, r in ref["runs"].items():
            for e, v in r["checks"].get("largest_x_E", {}).items():
                if not v < -1.5:
                    fails.append(f"{fam} {run}: largest x_E of {e} is {v}, not below -1.5")
            for e, v in r["checks"]["largest_y"].items():
                if not v < -1.5:
                    fails.append(f"{fam} {run}: largest y of {e} is {v}, not below -1.5")
        worst, f2 = route_agreement(inv, fam)
        fails += f2
        print(f"{fam}: route 1 against route 2, largest |form - target| / g(ts) = {worst:.3f}", flush=True)
    fails += known_rate(inv)
    missing = need_kinds - seen
    if missing:
        fails.append(f"series kinds not exercised: {sorted(missing)}")
    if "undefined ratio" not in survival_kinds:
        fails.append("no structurally zero cohort with an undefined ratio")
    want_plants = {"Pa1", "Pa2", "Pa3", "Pa4", "Pc1", "Pc2", "Pc3", "Pc4", "Pd1", "Pd3", "Pd4", "Pd5", "Pd6"}
    if plants != want_plants:
        fails.append(f"plant entries {sorted(plants)} != {sorted(want_plants)}")
    print(f"test_writer: {len(fails)} failures", flush=True)
    for f in fails[:50]:
        print("  ", f)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
