"""Plant scoring (CRITERIA.md section 6, as amendment 1 amends it; RULES.md section 14).

Each plant is scored by its named checks alone, in its must-catch run, with its honest run's first triple's
tolerance at h, formed with the filed constants (the ceilings where the note is missing). A plant is "caught",
"not caught" or "unscorable".
- A C2 catch counts only at a stepped entry, where the honest entry at h passes (R01) and tau_h is at most the
  reference's planted distance over the stepped entries (amendment 1, item 8).
- A C4 catch (Pd4's second check) counts at an output where the honest identity passes, with no sizing; either
  of a plant's checks catches it, and N01 applies per check (amendment 1, item 3).
- Q23 (amendment 1, item 13): a plant is unscorable where its honest run's verdict is refused, or where every
  entry its named checks read lies on a refused or missing honest rung. Pd1's C1 check reads no honest rung.
"""

import copy

import numpy as np

import criteria as cr
import identities
import plantdefs as pd
from evaluate import RunResult, _equal_series, class_run, completed, engine_values, main_judged, ref_series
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

    def summary(self):
        return {"plant": self.plant, "outcome": self.outcome, "cause": self.cause,
                "catches": self.catches[:20], "honest_passing_entries": self.honest_passing, "held": self.held}


def _unscorable(r, cause):
    r.outcome, r.cause = "unscorable", cause
    return r


def score(plant, fam, first, ref, consts, results, q18=True):
    """Score one plant. `first`: the first triple's TableFolder; `results`: the honest runs' first-triple
    RunResults, whose tau_h the catches read."""
    r = _score(plant, fam, first, ref, consts, results, q18)
    if r.outcome in ("caught", "not caught") and r.held:
        r.outcome = "held"   # an open question could still change it (none is open after amendment 1)
    return r


def _score(plant, fam, first, ref, consts, results, q18):
    d = pd.PLANTS[plant]
    r = PlantResult(plant)
    is_judge_plant = plant in fam.judge_plants
    honest = d["must"] if is_judge_plant else fam.runs[plant]["judged_as"]
    hres = results.get(honest)
    if hres is not None and hres.outcome() == "refused":
        return _unscorable(r, f"its honest run {honest} is refused")
    h_key = "0.5"
    honest_h = first.entries.get((honest, h_key)) if honest != "A restart" else None
    if is_judge_plant:
        if not completed(honest_h):
            return _unscorable(r, f"its entries read the honest entry {honest} at h, which is missing or refused")
        return _score_judge_plant(plant, fam, honest, honest_h, ref, consts, hres, r, q18)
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
        if e.plant_departs:
            return _unscorable(r, f"its entry {k}'s definition differs beyond its change: {e.plant_departs[0]}")
        for q, what in e.held:
            r.held.append((q, f"{k}: {what}"))
    if plant == "Pa5":
        return _score_pa5(fam, first, ents, r)
    pe = ents[h_key]
    kind = d["checks"][0][0]
    if kind == "C1":
        return _score_c1(fam, plant, honest, pe, r, q18)   # reads no honest rung (Q23)
    if not completed(honest_h):
        return _unscorable(r, f"its checks read the honest entry {honest} at h, which is missing or refused")
    neg = d["negative"]
    if neg is not None:
        series = fam.physical(fam.table_series(honest, labelled=True))
        if neg == "physical_less_generations":
            series = {n: s for n, s in series.items() if not s.attrs.get("generation")}
        nc = RunResult(fam.name, plant, (h_key,))
        _equal_series(nc, "negative control", h_key, pe, honest_h, series, lambda t: True)
        if nc.fails:
            return _unscorable(r, f"its negative control fails: {nc.fails[0][1]} {nc.fails[0][2]}")
    if kind == "E3":
        return _score_e3(fam, first, pe, consts, r)
    catches, passing = _c2_series_catches(plant, fam, honest, honest_h, lambda n: engine_values(pe, n), ref, hres,
                                          pd.named_readouts(fam, plant, honest), q18)
    return _decide(r, catches, passing)


def _c2_series_catches(plant, fam, honest, honest_h, plant_vals, ref, hres, names, q18):
    """C2 with one step at h over series readouts, at their stepped entries only (amendment 1, item 8).
    Returns (catches, the number of honest-passing entries)."""
    refrun = fam.reference_run(honest)
    pub = fam.published(honest)
    catches, passing = [], 0
    for name in names:
        s = pub.get(name)
        ro = hres.readouts.get(name) if hres else None
        if s is None or ro is None or "tau" not in ro:
            continue   # no tolerance at h: the entries read a refused or missing honest rung
        tau = ro["tau"]
        dist = planted_distance(ref, plant, name)
        rs = ref_series(ref, fam, refrun, name)
        mask = fam.constant_mask(s, class_run(fam, refrun, s), q18)
        yh = engine_values(honest_h, name)
        yp = plant_vals(name)
        for i, m in enumerate(mask):
            if m is not False:
                continue
            yref = float(rs["value"][i])
            ok_h = abs(float(yh[i]) - yref) <= tau
            passing += ok_h
            if ok_h and dist is not None and tau <= dist and abs(float(yp[i]) - yref) > tau:
                catches.append((name, fam.times[i]))
    return catches, passing


def _decide(r, catches, passing):
    """N01 and the catch: no honest-passing entry leaves the plant unscorable, and N01 governs FR-47's rule."""
    r.catches, r.honest_passing = catches, passing
    if passing == 0:
        r.outcome, r.cause = "unscorable", "no honest-passing entry among its named readouts (N01)"
    else:
        r.outcome = "caught" if catches else "not caught"
    return r


def _score_c1(fam, plant, honest, pe, r, q18):
    refrun = fam.reference_run(honest)
    pub = fam.published(honest)
    for name in pd.named_readouts(fam, plant, honest):
        s = pub[name]
        bad = cr.c1(engine_values(pe, name), fam.constant_mask(s, class_run(fam, refrun, s), q18))
        if bad:
            r.catches.append((name, fam.times[bad[0]]))
    r.outcome = "caught" if r.catches else "not caught"
    return r


def _score_e3(fam, first, pe, consts, r):
    a = first.entries.get(("A", "0.5"))
    if not completed(a):
        return _unscorable(r, "its E3 check reads A at h, which is missing or refused")
    S_h = fam.horizon / 0.5
    labs = {n: s for n, s in fam.table_series("A", labelled=True).items() if s.kind == "label"}
    for name, s in labs.items():
        s_y = float(np.max(np.abs(a.series[s.scale[1]])))
        rho = consts["kappa_R"] * cr.EPS * S_h * s_y
        dev = np.abs(pe.series[name] - a.series[name])
        if (dev > rho).any():
            r.catches.append((name, fam.times[int(np.argmax(dev))]))
    r.outcome = "caught" if r.catches else "not caught"
    return r


def _score_pa5(fam, first, ents, r):
    a = first.entries.get(("A", "0.5"))
    if not completed(a):
        return _unscorable(r, "its E2 check reads A at h, which is missing or refused")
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


def _summed_loss(fam, run, entry, consts):
    steps = fam.horizon / 0.5
    return [x for x in identities.identities(fam, run, entry.series, entry.t, steps, consts, labelled=True)
            if x.name.startswith("summed_loss")]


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
        planted = copy.copy(honest_h)
        planted.series = dict(honest_h.series)
        planted.series[pd.PD4_SERIES] = honest_h.series[pd.PD4_REPLACEMENT].copy()
        # C2 on int_D_row@R@cell_0, with one step
        c2_catches, c2_passing = _c2_series_catches(plant, fam, honest, honest_h,
                                                    lambda n: engine_values(planted, n), ref, hres,
                                                    [pd.PD4_SERIES], q18)
        # C4's summed loss on the planted record, at the outputs where the honest identity passes (R01 carried
        # over, amendment 1, item 3 (a)); no sizing
        honest_ok = {x.name: {row[0]: row[3] for row in x.rows} for x in _summed_loss(fam, honest, honest_h, consts)}
        c4_catches, c4_passing = [], 0
        for x in _summed_loss(fam, honest, planted, consts):
            for i, residual, bound, ok in x.rows:
                if honest_ok.get(x.name, {}).get(i):
                    c4_passing += 1
                    if not ok:
                        c4_catches.append((f"C4 {x.name}", fam.times[i]))
        r.catches = c2_catches + c4_catches
        r.honest_passing = c2_passing + c4_passing
        if c2_passing == 0 and c4_passing == 0:
            r.outcome, r.cause = "unscorable", "neither named check has a scorable entry (N01, per check)"
        else:
            r.outcome = "caught" if r.catches else "not caught"   # either check catches (amendment 1, item 3 (b))
        return r
    if plant in ("Pc3", "Pd3"):
        cohorts = fam.cohorts if plant == "Pc3" else [c for c in fam.cohorts if c["name"] == pd.PD3_COHORT]
        catches, passing = [], 0
        main = main_judged(fam) if fam.reference_run(honest) == ZERO_RATE_RUN else fam.reference_run(honest)
        rr2 = ref.runs[main]["route2"]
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
            return _unscorable(r, "the honest survival readout has no tolerance at h (N01)")
        main = main_judged(fam)
        for ts in c["ts_s"]:
            ro = hres.readouts.get(f"survival/{c['name']}/ratio@{ts}")
            e = ref.runs[main]["survival"].get((c["name"], ts))
            if ro is None or e is None or e["ratio"] is None or e["ratio"].get("class") != "stepped":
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
