"""The rotary-load-v1 references' writer (SPEC.md 6, 7, 8).

  python write_references.py --revision <40 hex> --out <dir>

reads validation/rotary_load/spec/inputs.json and <out>/inputs_invented.json, and writes, in this order,
reference_invented.json, then reference_arm3.json to reference_arm6.json. Every file's bytes are fixed by its
values (sorted keys, fixed separators, no timestamps); run times go to a separate file, outside <out>.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from decimal import Decimal as D
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rl_core import s40, CONSTANTS_LITERAL, frac                                   # noqa: E402
from rl_held import HeldWorld                                                      # noqa: E402
from rl_pools import PoolWorld                                                     # noqa: E402
import build_held as BH                                                            # noqa: E402
import build_pool as BP                                                            # noqa: E402
import build_reg as BR                                                             # noqa: E402

SPEC_INPUTS = os.path.join(HERE, "..", "spec", "inputs.json")

# CRITERIA.md 6.1's record and mapping places, and the stall world of check 7
REGISTERED_PLACES = {
    "stall": ["S"],
    "P10": ("L1-0", Fraction(1, 256)),
    "S_record": ("W4a", Fraction(1, 128)),          # P11, P12, P13, P15
    "P14": "W4a",
    "P16": ("W4a h=0.015625 restart",),
    "P17": ("T5f", Fraction(1, 256)),
    "register_e": "G6a",                            # P18, P19, P20
    "P21": ["G6a", "G6b", "G6c"],
}
# the invented file's places, one world of each kind (SPEC.md 7)
INVENTED_PLACES = {
    "stall": ["inv-S", "inv-Gb"],                   # reading 1, item 7: every world a stall by its structure
    "P10": ("inv-La-0", Fraction(3, 512)),
    "S_record": ("inv-Fa", Fraction(3, 256)),
    "P14": "inv-Fa",
    "P16": ("inv-Fa h=0.0234375 restart",),
    "P17": ("inv-Tf", Fraction(3, 512)),
    "register_e": "inv-Ga",
    "P21": ["inv-Ga", "inv-Gb", "inv-Gc"],
}


def canon(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
            + "\n").encode("ascii")


def strip_private(rows):
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]


def skeleton(arm, inputs_sha, revision):
    return {"kind": "rotary-load reference, version 1", "arm": arm, "inputs_sha256": inputs_sha,
            "constants": dict(CONSTANTS_LITERAL), "worlds": {}, "cases": {}, "register": {}, "plants": [],
            "plants_reported": [], "planted_series": {}, "checks": [], "reported": [],
            "provenance": {"revision": revision, "sha256_of_this_file_excluded": True,
                           "criteria_tag": "rotary-load-criteria-2026-11-29"}}


def rep(doc, name, value):
    doc["reported"].append({"name": name, "value": s40(value) if not isinstance(value, str) else value})


def world_arms(inputs):
    arms = {}
    for r in inputs["runs"]:
        arms.setdefault(r["world"], r["arm"])
    return arms


def steps_of(runs, world, roles=("judged",)):
    return BH.run_steps(runs, world, roles)


# ---------------------------------------------------------------------------------------------- arms 3, 5

def build_held_arm(doc, inputs, names, arm, places, log):
    runs = inputs["runs"]
    ws = {}
    for name in names:
        t0 = time.perf_counter()
        w = HeldWorld(name, inputs["worlds"][name])
        ws[name] = w
        doc["worlds"][name] = BH.world_doc(w)
        doc["cases"][name] = BH.cases_doc(w)
        steps = steps_of(runs, name)
        if w.turned:
            doc["checks"] += [BH.check1(w), BH.check2(w), BH.check3(w)]
            rep(doc, "3 %s identities on the 40-digit strings, over their accuracies" % name, BH.check3_strings(w))
            doc["checks"].append(BH.check9(w))
        else:
            doc["checks"].append(BH.check5(w))
        c10, per = BH.check10(w, steps)
        doc["checks"].append(c10)
        for h, v in per.items():
            rep(doc, "10 %s largest fraction at h=%r" % (name, float(h)), v)
        if name in places["stall"]:
            doc["checks"].append(BH.check7(w))
        log("  %s done in %.1fs" % (name, time.perf_counter() - t0))
    # engine plants of this arm
    for r in runs:
        if r["role"] != "plant" or r["arm"] != arm:
            continue
        pid, wn = r["plant"], r["world"]
        w = ws[wn]
        h = Fraction(r["step"]["s"])
        step_s = r["step"]["s"]
        check = "C3.1" if arm == 3 else "C5.1"
        fn = {"P1": BH.plant_P1, "P2": BH.plant_P2, "P3": BH.plant_P3, "P5": BH.plant_P5, "P8": BH.plant_P8,
              "P9": BH.plant_P9}.get(pid)
        if fn is not None:
            rows, reps, ps = fn(w, h, step_s, r["name"])
        elif pid == "P4":
            rows, reps, ps = BH.plant_P4(w, h, step_s, r["name"], check)
        elif pid == "P6":
            rows, reps, ps = BH.plant_P6(w, h, step_s, r["name"], check)
        else:
            raise ValueError("an engine plant of arm %d not sized here: %s" % (arm, pid))
        doc["plants"] += rows
        doc["plants_reported"] += reps
        for key, val in ps.items():
            doc["planted_series"].setdefault(pid, {}).update({key: val})
    # record and mapping plants of this arm
    if arm == 3 and places["P10"][0] in ws:
        wn, h = places["P10"]
        doc["plants"] += BH.plant_P10(ws[wn], h, float(h))
    if arm == 5 and places["P17"][0] in ws:
        wn, h = places["P17"]
        doc["plants"] += BH.plant_P17(ws[wn], h, float(h))
    return ws


# --------------------------------------------------------------------------------------------------- arm 4

def build_pool_arm(doc, inputs, names, places, log):
    runs = inputs["runs"]
    retry = Fraction(inputs["retry"]["arm4_step_s"]) if inputs["retry"].get("arm4_step_s") else None
    for name in names:
        t0 = time.perf_counter()
        w = PoolWorld(name, inputs["worlds"][name])
        steps = steps_of(runs, name)
        assert len(steps) == 3, (name, steps)
        R = BP.PoolRef(w, steps, retry, log=log)
        log("  %s trajectory by two methods in %.1fs (largest difference over scale %.2e)" %
            (name, time.perf_counter() - t0, float(R.diffAB)))
        doc["worlds"][name] = R.world_doc()
        doc["cases"][name] = R.cases_doc()
        doc["checks"].append(R.check4())
        rep(doc, "4 %s methods A and B, largest difference over scale" % name, R.diffAB)
        doc["checks"].append(R.check9())
        c10, per = R.check10()
        doc["checks"].append(c10)
        for h, v in per.items():
            rep(doc, "10 %s largest fraction at h=%r" % (name, float(h)), v)
        ident, starts = R.check10_parts()
        rep(doc, "10 %s largest fraction of the three identities, every step" % name, ident)
        rep(doc, "10 %s largest fraction of the four starts, every step" % name, starts)
        all_steps = list(steps) + ([retry] if retry else [])
        c12, smallest = R.check12(all_steps)
        doc["checks"].append(c12)
        rep(doc, "12 %s smallest ratio of a heat's rate at the inner stage to its rate at the step's start" % name,
            smallest)
        R.model_tolerances(steps)
        for y, q in R.model_orders.items():
            if q is not None:
                rep(doc, "model %s %s order of the explicit pair at the registered steps" % (name, y), q)
        for y, tv in R.tau_exp.items():
            rep(doc, "model %s %s expected honest tolerance (3 est + a_min + e_round)" % (name, y), tv)
        log("  %s checks and model in %.1fs" % (name, time.perf_counter() - t0))
        if name == places["P14"]:
            p7 = [r for r in runs if r["plant"] == "P7" and r["world"] == name]
            assert len(p7) == 1 and Fraction(p7[0]["step"]["s"]) == steps[2]
            sup = [r for r in runs if r["name"] == places["P16"][0]][0]
            tr = Fraction(sup["variant"].split("restart at ")[1].split(" s")[0])
            rows, reps, ps = BP.plants_arm4(R, steps, (Fraction(sup["step"]["s"]), tr), p7[0]["name"], log=log)
            rep(doc, "P7 %s planted trajectory, extrapolation against quadrature, largest relative difference"
                % name, R.p7_diff)
            doc["plants"] += rows
            doc["plants_reported"] += reps
            for key, val in ps.items():
                doc["planted_series"].setdefault(key, {}).update(val)
            log("  %s plants in %.1fs" % (name, time.perf_counter() - t0))


# --------------------------------------------------------------------------------------------------- arm 6

def build_reg_arm(doc, inputs, names, places, log):
    gs = {}
    for name in names:
        g = BR.RegWorld(name, inputs["worlds"][name])
        gs[name] = g
        doc["register"][name] = g.doc()
        doc["checks"].append(BR.check6(g))
        if name in places["stall"]:
            doc["checks"].append(BH.chk("7 " + name, abs(g.aff), D("1e-14")))      # the register's A - w
    if places["register_e"] in gs:
        doc["plants"] += BR.plants_arm6(gs, places["P21"], places["register_e"])


# ------------------------------------------------------------------------------------------ checks 8, 11

def grid_ok(t, h, end):
    q = Fraction(t)
    return (q / h).denominator == 1 and 0 <= q <= end


def check8(doc, inputs):
    """Every published time on its world's grid, in exact arithmetic (SPEC.md 0)."""
    runs = inputs["runs"]
    bad = 0
    coarse = {}
    for r in runs:
        if r["step"] is not None:
            h = Fraction(r["step"]["s"])
            coarse[r["world"]] = max(coarse.get(r["world"], h), h)
    retry = inputs["retry"].get("arm4_step_s")
    for wn, wd in doc["worlds"].items():
        end = frac(inputs["worlds"][wn]["end_s"])
        for t in wd["times_s"]:
            bad += 0 if grid_ok(t, coarse[wn], end) else 1
        if inputs["worlds"][wn]["outputs_s"] != wd["times_s"]:
            bad += 1
    for wn, cd in doc["cases"].items():
        end = frac(inputs["worlds"][wn]["end_s"])
        if cd["segments"]:
            for s in cd["segments"]:
                bad += 0 if grid_ok(s["from_s"], coarse[wn], end) else 1
                bad += 0 if grid_ok(s["to_s"], coarse[wn], end) else 1
    for row in doc["plants"]:
        if row["time_s"] is None:
            continue
        wn = row["world"]
        end = frac(inputs["worlds"][wn]["end_s"])
        bad += 0 if grid_ok(row["time_s"], coarse[wn], end) else 1
        bad += 0 if grid_ok(row["time_s"], Fraction(row["step_s"]), end) else 1
    for e in doc["plants_reported"]:
        run = [r for r in runs if r["name"] == e["run"]][0]
        h = Fraction(run["step"]["s"])
        end = frac(inputs["worlds"][run["world"]]["end_s"])
        for t in e["times_s"]:
            bad += 0 if grid_ok(t, h, end) else 1
    for pid, d in doc["planted_series"].items():
        for key, ser in d.items():
            wn, hs = key.split("|")
            h = Fraction(float(hs))
            end = frac(inputs["worlds"][wn]["end_s"])
            for y, s in ser.items():
                for t in s["times_s"]:
                    bad += 0 if grid_ok(t, h, end) else 1
    return BH.chk("8", D(bad), D(0))


def check11(doc):
    """Reading 1, item 1: the statistic is the smallest margin over the file's non-E rows, at least 10. P14's
    planted order (at most 1.25) and every E row's non-zero distance are checked here too, outside the entry."""
    smallest = None
    extra = []
    for row in doc["plants"]:
        if row["class"] == "E":
            if D(row["distance"]) == 0 or D(row["expected_count"]) < 1:
                extra.append("11 (an E row of zero distance or count: %s)" % row["plant"])
            continue
        m = D(row["margin"])
        smallest = m if smallest is None else min(smallest, m)
        if row["plant"] == "P14":
            q = D(row["planted_order"])
            rep(doc, "11 P14 %s %s planted order at the registered steps (at most 1.25)" % (row["world"], row["series"]), q)
            if q > D("1.25"):
                extra.append("11 (P14's planted order above 1.25: %s)" % row["series"])
    rep(doc, "11 the smallest margin of the file's non-E plant rows (at least 10)", smallest)
    return BH.chk_ge("11", smallest, D(10)), extra


def finish(doc, inputs):
    doc["checks"].append(check8(doc, inputs))
    doc["plants"] = strip_private(doc["plants"])
    c11, extra = check11(doc)
    doc["checks"].append(c11)
    failing = [c["name"] for c in doc["checks"] if not c["passes"]] + extra
    return failing


# ----------------------------------------------------------------------------------------------------- main

def build(inputs, inputs_sha, arms, revision, places, arm_label, log):
    doc = skeleton(arm_label, inputs_sha, revision)
    wa = world_arms(inputs)
    for arm in arms:
        names = sorted(n for n, a in wa.items() if a == arm)
        log(" arm %d: %s" % (arm, ", ".join(names)))
        if arm in (3, 5):
            build_held_arm(doc, inputs, names, arm, places, log)
        elif arm == 4:
            build_pool_arm(doc, inputs, names, places, log)
        elif arm == 6:
            build_reg_arm(doc, inputs, names, places, log)
    failing = finish(doc, inputs)
    return doc, failing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--times", required=True, help="the run-times file, outside --out")
    ap.add_argument("--only", default=None, help="comma list of: invented,3,4,5,6")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else {"invented", "3", "4", "5", "6"}
    os.makedirs(a.out, exist_ok=True)
    times = {}

    def log(msg):
        print(msg, flush=True)
    stops = []
    # the invented files first (README.md)
    if "invented" in only:
        t0 = time.perf_counter()
        raw = open(os.path.join(a.out, "inputs_invented.json"), "rb").read()
        inv = json.loads(raw)
        log("invented: inputs %s" % hashlib.sha256(raw).hexdigest())
        doc, failing = build(inv, hashlib.sha256(raw).hexdigest(), [3, 4, 5, 6], a.revision, INVENTED_PLACES, 0,
                             log)
        open(os.path.join(a.out, "reference_invented.json"), "wb").write(canon(doc))
        times["reference_invented.json"] = round(time.perf_counter() - t0, 1)
        if failing:
            stops.append(("reference_invented.json", failing))
    raw = open(SPEC_INPUTS, "rb").read()
    inputs = json.loads(raw)
    sha = hashlib.sha256(raw).hexdigest()
    for arm in (3, 4, 5, 6):
        if str(arm) not in only:
            continue
        t0 = time.perf_counter()
        log("arm %d" % arm)
        doc, failing = build(inputs, sha, [arm], a.revision, REGISTERED_PLACES, arm, log)
        fn = "reference_arm%d.json" % arm
        open(os.path.join(a.out, fn), "wb").write(canon(doc))
        times[fn] = round(time.perf_counter() - t0, 1)
        if failing:
            stops.append((fn, failing))
    with open(a.times, "w") as f:
        json.dump({"seconds": times}, f, sort_keys=True, indent=1)
    if stops:
        for fn, failing in stops:
            print("FAILING CHECKS in %s: %s" % (fn, failing))
        sys.exit(2)
    print("all checks pass")


if __name__ == "__main__":
    main()
