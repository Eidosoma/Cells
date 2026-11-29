"""Plant scoring (CRITERIA.md section 6; RULES.md section 14).

Each plant is scored by its named check alone, in its must-catch run, with its honest run's first triple's
tolerance at h. A plant is "caught", "not caught", "unscorable" or "held" (its outcome rests on an open
question: Q5, Q13 or Q23).
"""

import copy

import numpy as np

import criteria as cr
import identities
import plantdefs as pd
from evaluate import _equal_series, engine_values, formable, main_judged, ref_series, class_run, RunResult
from model import ZERO_RATE_RUN
from reference import planted_distance
from table import check_entry


class PlantResult:
    def __init__(self, plant):
        self.plant = plant
        self.outcome = None
        self.cause = None
        self.catches = []
        self.honest_passing = 0
        self.held = []
        self.confirm = {"Q21"}

    def summary(self):
        return {"plant": self.plant, "outcome": self.outcome, "cause": self.cause,
                "catches": self.catches[:20], "honest_passing_entries": self.honest_passing,
                "held": self.held, "to_confirm": sorted(self.confirm)}


def _unscorable(r, cause):
    r.outcome, r.cause = "unscorable", cause
    return r


def score(plant, fam, first, ref, consts, results, q18=None):
    """Score one plant. `first`: the first triple's TableFolder; `results`: the honest runs' RunResults."""
    r = _score(plant, fam, first, ref, consts, results, q18)
    if r.outcome in ("caught", "not caught") and r.held:
        # A held item (Q23, or a C0 item of its entries such as Q3, Q4, Q10 or Q11) could still make the plant
        # unscorable, or change its catch.
        r.outcome = "held"
    return r


def _score(plant, fam, first, ref, consts, results, q18=None):
    d = pd.PLANTS[plant]
    r = PlantResult(plant)
    is_judge_plant = plant in fam.judge_plants
    run = plant
    honest = d["must"] if is_judge_plant else fam.runs[plant]["judged_as"]
    hres = results.get(honest)
    # The honest run refused (Q23 where it also fails with a refused or missing rung)
    if hres is not None:
        if hres.outcome() == "refused":
            return _unscorable(r, f"its honest run {honest} is refused")
        if hres.outcome() == "fail" and hres.refusals:
            r.held.append(("Q23", f"{honest} fails with a refused or missing rung"))
    h_key = "0.5"
    honest_h = first.entries.get((honest, "part 2" if honest == "A restart" else h_key))
    if is_judge_plant:
        if not formable(honest_h) or honest_h.status != "completed":
            return _unscorable(r, f"its honest entry {honest} at h is missing or refused")
        return _score_judge_plant(plant, fam, honest, honest_h, ref, consts, hres, r, q18)
    # A table plant
    keys = ("part 1", "part 2") if plant == "Pa5" else (h_key,)
    ents = {k: first.entries.get((plant, k)) for k in keys}
    for k, e in ents.items():
        if e is None:
            return _unscorable(r, f"its entry {k} is missing")
        if e.c0_refused:
            return _unscorable(r, f"its entry {k} is refused by C0: {'; '.join(e.faults[:3])}")
        if e.status != "completed":
            return _unscorable(r, f"its entry {k} is refused by the engine ({e.refusal_kind})")
        if e.raw.get("energy_check") is not None:
            return _unscorable(r, f"its entry {k} carries an energy check")
        for q, what in e.held:
            r.held.append((q, f"{k}: {what}"))
    if plant == "Pa5":
        return _score_pa5(fam, first, ents, r)
    if not formable(honest_h) or honest_h.status != "completed":
        return _unscorable(r, f"its honest entry {honest} at h is missing or refused")
    pe = ents[h_key]
    # Negative control
    neg = d["negative"]
    if neg is not None:
        series = fam.physical(fam.table_series(honest, labelled=True))
        if neg == "physical_less_generations":
            series = {n: s for n, s in series.items() if not s.attrs.get("generation")}
        nc = RunResult(fam.name, plant, (h_key,))
        _equal_series(nc, "negative control", h_key, pe, honest_h, series, lambda t: True)
        if nc.fails:
            return _unscorable(r, f"its negative control fails: {nc.fails[0][1]} {nc.fails[0][2]}")
    kind = d["checks"][0][0]
    if kind == "E3":
        return _score_e3(fam, first, pe, consts, r)
    if kind == "C1":
        return _score_c1(fam, plant, honest, pe, r, q18)
    return _score_c2(plant, fam, honest, honest_h, pe, ref, hres, r, q18)


def _c2_series_catches(plant, fam, honest, honest_h, plant_vals, ref, hres, names, q18):
    """C2 with one step at h over series readouts. Returns (catches, honest_passing, catches_q13, passing_q13),
    the second pair counting the constant entries too (Q13's other reading)."""
    refrun = fam.reference_run(honest)
    pub = fam.published(honest)
    catches, passing, catches2, passing2 = [], 0, [], 0
    for name in names:
        s = pub.get(name)
        ro = hres.readouts.get(name) if hres else None
        if s is None or ro is None or "tau" not in ro:
            continue
        tau = ro["tau"]
        dist = planted_distance(ref, plant, name)
        rs = ref_series(ref, fam, refrun, name)
        mask = fam.constant_mask(s, class_run(fam, refrun, s), q18)
        yh = engine_values(honest_h, name)
        yp = plant_vals(name)
        for i, m in enumerate(mask):
            if m is None:
                continue
            yref = float(rs["value"][i])
            ok_h = abs(float(yh[i]) - yref) <= tau
            hit = ok_h and dist is not None and tau <= dist and abs(float(yp[i]) - yref) > tau
            if m is False:
                passing += ok_h
                passing2 += ok_h
                if hit:
                    catches.append((name, fam.times[i]))
                    catches2.append((name, fam.times[i]))
            else:
                passing2 += ok_h
                if hit:
                    catches2.append((name, fam.times[i]))
    return catches, passing, catches2, passing2


def _decide(r, catches, passing, catches2=None, passing2=None):
    """N01, R01 and the catch, with Q13's two readings where they are given."""
    def one(c, p):
        if p == 0:
            return "unscorable", "no honest-passing entry among its named readouts (N01)"
        return ("caught", None) if c else ("not caught", None)
    a = one(catches, passing)
    if catches2 is None:
        r.outcome, r.cause = a
        r.catches, r.honest_passing = catches, passing
        return r
    b = one(catches2, passing2)
    r.catches, r.honest_passing = catches, passing
    if a[0] == b[0]:
        r.outcome, r.cause = a
    else:
        r.outcome = "held"
        r.held.append(("Q13", f"stepped entries only: {a[0]}; with the constant entries: {b[0]}"))
    return r


def _score_c2(plant, fam, honest, honest_h, pe, ref, hres, r, q18):
    names = pd.named_readouts(fam, plant, honest)
    c, p, c2, p2 = _c2_series_catches(plant, fam, honest, honest_h, lambda n: engine_values(pe, n), ref, hres,
                                      names, q18)
    return _decide(r, c, p, c2, p2)


def _score_c1(fam, plant, honest, pe, r, q18):
    names = pd.named_readouts(fam, plant, honest)
    refrun = fam.reference_run(honest)
    pub = fam.published(honest)
    for name in names:
        s = pub[name]
        mask = fam.constant_mask(s, class_run(fam, refrun, s), q18)
        bad = cr.c1(engine_values(pe, name), mask)
        if bad:
            r.catches.append((name, fam.times[bad[0]]))
    r.outcome = "caught" if r.catches else "not caught"
    return r


def _score_e3(fam, first, pe, consts, r):
    a = first.entries.get(("A", "0.5"))
    if not formable(a) or a.status != "completed":
        return _unscorable(r, "A at h is missing or refused")
    S_h = fam.horizon / 0.5
    labs = {n: s for n, s in fam.table_series("A", labelled=True).items() if s.kind == "label"}
    for name, s in labs.items():
        s_y = float(np.max(np.abs(a.series[s.scale[1]])))
        rho = consts["kappa_R"] * cr.EPS * S_h * s_y
        dev = np.abs(pe.series[name] - a.series[name])
        if (dev > rho).any():
            r.catches.append((name, fam.times[int(np.argmax(dev))]))
    r.outcome = "caught" if r.catches else "not caught"
    r.confirm.add("Q20")
    return r


def _score_pa5(fam, first, ents, r):
    a = first.entries.get(("A", "0.5"))
    if not formable(a) or a.status != "completed":
        return _unscorable(r, "A at h is missing or refused")
    cp = fam.block["restart"]["checkpoint_s"]
    series = fam.table_series("A restart", labelled=True)
    nc = RunResult(fam.name, "Pa5", ("part 1",))
    _equal_series(nc, "negative control", "part 1", ents["part 1"], a, series, lambda t: t <= cp)
    if nc.fails:
        return _unscorable(r, f"its part 1 departs from A: {nc.fails[0][1]} {nc.fails[0][2]}")
    e2 = RunResult(fam.name, "Pa5", ("part 2",))
    _equal_series(e2, "E2", "part 2", ents["part 2"], a, series, lambda t: t >= cp)
    r.catches = [(x[1], x[2]) for x in e2.fails]
    r.outcome = "caught" if r.catches else "not caught"
    return r


def _score_judge_plant(plant, fam, honest, honest_h, ref, consts, hres, r, q18):
    if plant == "Pd2":
        raw = copy.deepcopy(honest_h.raw)
        raw["series"].pop(pd.PD2_SERIES, None)
        ent = check_entry(fam, honest, "0.5", raw)
        named = [f for f in ent.faults if pd.PD2_SERIES in f and "missing" in f]
        r.catches = named
        r.outcome = "caught" if named else "not caught"
        return r
    if plant == "Pd4":
        planted = copy.deepcopy(honest_h)
        planted.series = dict(honest_h.series)
        planted.series[pd.PD4_SERIES] = honest_h.series[pd.PD4_REPLACEMENT].copy()
        c, p, c2, p2 = _c2_series_catches(plant, fam, honest, honest_h, lambda n: engine_values(planted, n), ref,
                                          hres, [pd.PD4_SERIES], q18)
        tmp = PlantResult(plant)
        _decide(tmp, c, p, c2, p2)
        steps = fam.horizon / 0.5
        res4 = [x for x in identities.identities(fam, honest, planted.series, planted.t, steps, consts,
                                                  labelled=True) if x.name.startswith("summed_loss")]
        c4_fires = any(not x.ok for x in res4)
        r.catches = tmp.catches + ([("C4 summed loss", None)] if c4_fires else [])
        r.honest_passing = tmp.honest_passing
        c2_caught = tmp.outcome == "caught"
        if tmp.outcome == "held":
            r.held += tmp.held
        if c2_caught and c4_fires:
            r.outcome = "caught"
            r.held.append(("Q5", "C4's catch rule: both checks fire, so either reading catches"))
        elif not c2_caught and not c4_fires and tmp.outcome in ("not caught", "unscorable"):
            r.outcome, r.cause = tmp.outcome, tmp.cause
        else:
            r.outcome = "held"
            r.held.append(("Q5", f"C2 {tmp.outcome}; C4's summed loss {'fires' if c4_fires else 'does not fire'}"))
        return r
    if plant in ("Pc3", "Pd3"):
        cohorts = fam.cohorts if plant == "Pc3" else [c for c in fam.cohorts if c["name"] == pd.PD3_COHORT]
        catches, passing = [], 0
        for c in cohorts:
            kw = {"beta_zero": True} if plant == "Pc3" else {"loss_routes": {
                fam.chains[c["chain"]]["cell"]: [pd.PD3_ROUTE]}}
            try:
                planted = cr.route2_form(fam, c, honest_h.series, honest, **kw)
            except cr.InsufficientResolution as exc:
                return _unscorable(r, f"route 2 cannot be formed: {exc}")
            for q in list(c["places"]) + ["total"]:
                name = f"route2/{c['name']}@{q}"
                ro = hres.readouts.get(name) if hres else None
                if ro is None or "entries" not in ro:
                    continue
                dist = planted_distance(ref, plant, pd.route2_quantity(c["name"], q))
                main = main_judged(fam) if fam.reference_run(honest) == ZERO_RATE_RUN else fam.reference_run(honest)
                rr2 = ref.runs[main]["route2"]
                for x in ro["entries"]:
                    ts = x["ts"]
                    yref = rr2[(c["name"], ts, q)]["entry"]["value"]
                    passing += x["pass"]
                    if x["pass"] and dist is not None and x["tau"] <= dist and abs(planted[ts][q] - yref) > x["tau"]:
                        catches.append((name, ts))
        return _decide(r, catches, passing)
    if plant == "Pd6":
        c = next(c for c in fam.cohorts if c["name"] == pd.PD6_COHORT)
        q = c["places"][0]
        n = honest_h.series[f"n_{c['row']}@{q}"]
        t2 = fam.index_of[c["t2_s"]]
        dist = planted_distance(ref, plant, pd.survival_quantity(c["name"]))
        catches, passing = [], 0
        surv = hres.readouts.get(f"survival/{c['name']}") if hres else None
        if surv is None or "tau" not in surv:
            return _unscorable(r, "the honest survival readout has no tolerance at h")
        main = main_judged(fam)
        for ts in c["ts_s"]:
            ro = hres.readouts.get(f"survival/{c['name']}/ratio@{ts}")
            e = ref.runs[main]["survival"].get((c["name"], ts))
            if ro is None or e is None or e["ratio"] is None:
                continue
            r_ref = e["ratio"]["value"]
            tol = cr.ratio_tolerance(surv["tau"], r_ref, e["alive_t2"]["value"])
            ok = ro["outcome"] == "pass"
            passing += ok
            planted = float(n[fam.index_of[ts]]) / float(n[t2])
            if ok and dist is not None and tol <= dist and abs(planted - r_ref) > tol:
                catches.append((pd.survival_quantity(c["name"]), ts))
        return _decide(r, catches, passing)
    raise ValueError(plant)
