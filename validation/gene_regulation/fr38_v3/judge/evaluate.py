"""Judging the runs: C1 to C4, survival, route 2 and E1 to E4 on one table folder; run verdicts (CRITERIA.md
section 4.1; RULES.md sections 8 to 13).

A result that rests on an open question is held: it is recorded with its question and never counted as a
pass or a fail. A definite fail stands whatever is held.
"""

import math

import numpy as np

import criteria as cr
import identities
from model import ZERO_RATE_RUN
from rulings import TO_CONFIRM

FIRST_KEYS = ("2.0", "1.0", "0.5")
RETRY_KEYS = ("1.0", "0.5", "0.25")
PARTS = ("part 1", "part 2")


class RunResult:
    def __init__(self, family, run, keys):
        self.family, self.run, self.keys = family, run, tuple(keys)
        self.fails = []          # (criterion, readout, detail)
        self.refusals = []       # (key, cause)
        self.inconclusive = []   # (readout, q)
        self.held = []           # (question, what)
        self.confirm = set()     # questions implemented as written, to confirm
        self.flags = []          # recorded for the checker
        self.readouts = {}       # readout -> {"outcome": ..., numbers}
        self.c4 = {}             # key -> [identities.Result]
        self.equalities = {}     # name -> detail

    def fail(self, criterion, readout, detail):
        self.fails.append((criterion, readout, detail))
        self._mark(readout, "fail")

    def hold(self, question, what, readout=None):
        self.held.append((question, what))
        if readout is not None:
            self._mark(readout, "held")

    def _mark(self, readout, outcome):
        rank = {"pass": 0, "inconclusive": 1, "refused": 2, "held": 3, "fail": 4}
        cur = self.readouts.setdefault(readout, {"outcome": "pass"})
        if rank[outcome] > rank[cur["outcome"]]:
            cur["outcome"] = outcome

    def outcome(self):
        """CRITERIA.md section 4.1, items 2 to 5."""
        if self.fails:
            return "fail"
        if self.refusals:
            return "refused"
        if self.inconclusive:
            return "inconclusive"
        return "pass"

    def final(self):
        """The outcome, or "held" where a held result could still change it (a fail stands regardless)."""
        o = self.outcome()
        if o == "fail" or not self.held:
            return o
        return "held"

    def summary(self):
        return {"run": self.run, "keys": list(self.keys), "outcome": self.outcome(), "final": self.final(),
                "fails": [list(x) for x in self.fails[:200]], "n_fails": len(self.fails),
                "refusals": [list(x) for x in self.refusals], "inconclusive": [list(x) for x in self.inconclusive],
                "held": sorted({f"{q}: {w}" for q, w in self.held})[:200], "n_held": len(self.held),
                "to_confirm": sorted(self.confirm), "flags": self.flags[:200]}


# ---------------------------------------------------------------------- helpers
def main_judged(fam):
    return [n for n, v in fam.runs.items() if v["role"] == "judged" and n != ZERO_RATE_RUN][0]


def engine_values(entry, name):
    """A series of an entry, with every net export formed from its two one-way parts (R09)."""
    if name.startswith("int_E@"):
        rest = name[len("int_E@"):]
        e, _, g = rest.partition("/")
        sfx = f"/{g}" if g else ""
        return entry.series[f"int_E_fwd@{e}{sfx}"] - entry.series[f"int_E_bwd@{e}{sfx}"]
    return entry.series[name]


def ref_series(ref, fam, refrun, name):
    """The reference's entry for a series of a run mapped to reference run `refrun` (RULES.md section 13)."""
    if refrun in ref.runs and name in ref.runs[refrun]["series"]:
        return ref.runs[refrun]["series"][name]
    if refrun == ZERO_RATE_RUN:
        main = main_judged(fam)
        return ref.runs.get(main, {}).get("series", {}).get(name)
    return None


def class_run(fam, refrun, s):
    """The run whose classes apply to series `s` of a run mapped to `refrun`."""
    if refrun == ZERO_RATE_RUN and s.attrs.get("route") not in fam.zero_rate:
        return main_judged(fam)
    return refrun


def scale_engine(fam, run, s, entry_h):
    """s_y on the engine's own series at h (READOUTS.md section 4)."""
    rule = s.scale
    if rule[0] == "max_abs":
        return float(np.max(np.abs(engine_values(entry_h, s.name))))
    if rule[0] == "max_abs_of":
        return float(np.max(np.abs(engine_values(entry_h, rule[1]))))
    if rule[0] == "heat":
        tot = 0.0
        heats = [n for n, x in fam.published(run).items() if x.kind == "heat"]
        acc = np.zeros(len(entry_h.t))
        for n in heats:
            acc = acc + np.abs(entry_h.series[n])
        tot = float(np.max(acc))
        return tot
    return float(np.max(np.abs(engine_values(entry_h, s.name))))


def p_of(s, consts):
    return consts["p_oneway"] if s.p == "note" else s.p


def kappa_of(s, consts):
    return consts["kappa_A"] if s.kappa == "A" else consts["kappa_L"]


def formable(entry):
    return entry is not None and not entry.c0_refused


def rung_state(res, entries, keys, honest=True):
    """Record each rung's refusal and engine stop; return the keys whose numbers are read."""
    read = []
    for k in keys:
        e = entries.get(k)
        if e is None:
            res.refusals.append((k, "missing"))
            continue
        if e.c0_refused:
            res.refusals.append((k, "C0: " + "; ".join(e.faults[:5])))
            continue
        read.append(k)
        if e.hash_refused:
            res.refusals.append((k, "the table is refused for its SHA256SUMS"))
        if e.departing:
            res.refusals.append((k, "energy_check departs (C0 refusal or departing execution: Q11)"))
            res.hold("Q11", f"{k}: whether its numbers are read")
        for question, what in e.held:
            res.hold(question, f"{k}: {what}")
        for fl in e.flags:
            res.flags.append(f"{k}: {fl}")
        if e.status == "refused":
            kind = e.refusal_kind
            if kind == "check" and honest:
                res.fail("stop", f"rung {k}", f"stopped by an engine check: {e.raw['refusal'].get('message')}")
            else:
                res.refusals.append((k, f"refused by the engine ({kind})"))
    return read


# ---------------------------------------------------------------------- a judged run
def evaluate_judged(fam, run, entries, ref, consts, keys=FIRST_KEYS, q18=None, judged_entries=None):
    """Every entry of a judged run (A, C, D or D rate0). `judged_entries`: D's entries, for D rate0's E4."""
    res = RunResult(fam.name, run, keys)
    refrun = fam.reference_run(run)
    pub = fam.published(run)
    read = rung_state(res, entries, keys)
    h = keys[-1]
    S_h = fam.horizon / float(h)
    if keys != FIRST_KEYS:
        res.confirm.add("Q20")
    complete = [k for k in keys if k in read and entries[k].status == "completed"]
    partial = [k for k in read if entries[k].status != "completed"]

    # C1, at every rung whose numbers are read
    for k in read:
        e = entries[k]
        n_t = len(e.t)
        for name, s in pub.items():
            if name not in e.series and not name.startswith("int_E@"):
                continue
            try:
                vals = engine_values(e, name)
            except KeyError:
                continue
            mask = fam.constant_mask(s, class_run(fam, refrun, s), q18)[:n_t]
            if any(m is None for m in mask):
                res.hold("Q18", f"{name} at t = 0: its class", readout=None)
            bad = cr.c1(vals, mask)
            if bad:
                what = f"{k}: {name} at {[e.t[i] for i in bad[:5]]} s is not +0.0"
                if k in partial:
                    res.hold("Q17", f"C1 on a refused rung's rows: {what}", readout=name)
                else:
                    res.fail("C1", name, what)

    # C2 and C3, where the three rungs completed
    if len(complete) == 3:
        e4, e2, e1 = (entries[k] for k in keys)
        for name, s in pub.items():
            rs = ref_series(ref, fam, refrun, name)
            if rs is None:
                res.fail("C0", name, "the reference has no such series")
                continue
            mask = fam.constant_mask(s, class_run(fam, refrun, s), q18)
            idx = [i for i, m in enumerate(mask) if m is False]
            if not idx:
                continue
            if any(m is None for m in mask):
                res.hold("Q18", f"{name}: whether t = 0 is compared")
            y4, y2, y1 = (engine_values(x, name)[idx] for x in (e4, e2, e1))
            yref = rs["value"][idx]
            eref = max(float(rs["accuracy"][i]) for i in idx)
            p = p_of(s, consts)
            if p is None:
                # An energy readout: reported with its gaps; no order is declared for it, so no tolerance.
                d1, d2 = float(np.max(np.abs(y2 - y1))), float(np.max(np.abs(y4 - y2)))
                res.readouts[name] = {"outcome": "pass", "status": "reported", "d1": d1, "d2": d2,
                                      "q": math.log2(d2 / d1) if d1 > 0.0 and d2 > 0.0 else None,
                                      "max_diff": float(np.max(np.abs(y1 - yref))), "e_ref": eref,
                                      "note": "no p is declared for an energy readout: no tolerance (Q25)"}
                res.confirm.add("Q25")
                continue
            out = cr.c2_readout(y4, y2, y1, yref, eref, p, kappa_of(s, consts), S_h,
                                scale_engine(fam, run, s, e1))
            out["status"] = s.status
            out["c3_kind"] = s.c3
            res.readouts.setdefault(name, {"outcome": "pass"}).update(out)
            if s.status == "reported":
                continue
            _c2_verdict(res, name, out, s.c3)

    # Survival and route 2
    if len(complete) == 3:
        _survival(res, fam, run, refrun, entries, keys, ref, consts, S_h)
        _route2(res, fam, run, refrun, entries, keys, ref, consts, S_h)

    # C4, at every rung whose numbers are read
    for k in read:
        e = entries[k]
        steps = fam.horizon / float(k)
        _c4(res, fam, run, e, k, steps, consts, labelled=fam.runs[run]["labelled"], partial=k in partial)

    # E4: D rate0 against D
    if run == ZERO_RATE_RUN and judged_entries is not None:
        series = fam.table_series(main_judged(fam), labelled=True)
        for k in keys:
            a, b = entries.get(k), judged_entries.get(k)
            if not (formable(a) and formable(b)):
                continue
            _equal_series(res, "E4", k, a, b, series, lambda i: True)
            _flag_other_keys(res, "E4", k, a, b, compare_checks=False)
    return res


def _c2_verdict(res, name, out, c3_kind):
    """CRITERIA.md section 4.1, items 2 and 4, for one judged readout."""
    if "max_diff" not in out:
        worst = max(out["entries"], key=lambda x: x["diff"] - x["tau"])
        out["max_diff"], out["tau"] = worst["diff"], worst["tau"]
    if out["c2_pass"]:
        if c3_kind == "judged" and out["resolved"] and not out["in_window"]:
            res.inconclusive.append((name, out["q"]))
            res._mark(name, "inconclusive")
        return
    if c3_kind == "judged":
        if out["resolved"] and not out["in_window"]:
            res.inconclusive.append((name, out["q"]))
            res._mark(name, "inconclusive")
        else:
            res.fail("C2", name, f"max |y_h - y_ref| {out['max_diff']!r} > tau {out['tau']!r}")
        return
    # C3 only reported (the four stage sums, route 2): Q12 where the order is resolved outside the window
    if out["resolved"] and not out["in_window"]:
        res.hold("Q12", f"{name}: C2 fails with its reported order {out['q']!r} outside the window", readout=name)
    else:
        res.fail("C2", name, f"max |y_h - y_ref| {out['max_diff']!r} > tau {out['tau']!r}")


def _survival(res, fam, run, refrun, entries, keys, ref, consts, S_h):
    main = main_judged(fam) if refrun == ZERO_RATE_RUN else refrun
    rsurv = ref.runs.get(main, {}).get("survival", {})
    e4, e2, e1 = (entries[k] for k in keys)
    for c in fam.cohorts:
        name = f"survival/{c['name']}"
        samples = [c["t2_s"]] + list(c["ts_s"])
        idx = [fam.index_of[t] for t in samples]
        cnt = {k: cr.survival_counts(entries[k].series, c["places"], c["label"], c["row"], idx) for k in keys}
        const = [fam.cohort_constant(c, t, main) for t in samples]
        # C1 on the constant counts, at every rung
        for k in keys:
            for j, t in enumerate(samples):
                if const[j] and cr.bits(cnt[k][j]) != 0:
                    res.fail("C1", name, f"{k}: the count at {t} s is not +0.0")
        st = [j for j in range(len(samples)) if not const[j]]
        if not st:
            continue
        refvals, refacc = [], []
        for j in st:
            t = samples[j]
            e = rsurv.get((c["name"], c["ts_s"][0])) if j == 0 else rsurv.get((c["name"], t))
            if e is None:
                res.fail("C0", name, f"the reference has no survival entry at {t} s")
                return
            x = e["alive_t2"] if j == 0 else e["alive_ts"]
            refvals.append(x["value"])
            refacc.append(x["accuracy"])
        y4 = np.asarray([cnt[keys[0]][j] for j in st])
        y2 = np.asarray([cnt[keys[1]][j] for j in st])
        y1 = np.asarray([cnt[keys[2]][j] for j in st])
        scale = 0.0
        tot = None
        for q in c["places"]:
            v = e1.series[f"n_{c['row']}@{q}"]
            tot = v.copy() if tot is None else tot + v
        scale = float(np.max(tot))
        out = cr.c2_readout(y4, y2, y1, np.asarray(refvals), max(refacc), 2, consts["kappa_L"], S_h, scale)
        out["status"], out["c3_kind"] = "judged", "judged"
        res.readouts.setdefault(name, {"outcome": "pass"}).update(out)
        _c2_verdict(res, name, out, "judged")
        # The ratio at each ts, the judge's own from the counts at h
        for j, ts in enumerate(c["ts_s"], start=1):
            e = rsurv.get((c["name"], ts))
            if e is None:
                res.fail("C0", f"{name}/ratio@{ts}", "the reference has no survival entry")
                continue
            ratio_e = cr.survival_ratio(cnt[keys[2]][0], cnt[keys[2]][j])
            r_ref = e["ratio"]["value"] if e.get("ratio") else None
            a2_ref = e["alive_t2"]["value"]
            outcome, detail = cr.ratio_entry(ratio_e, r_ref, out["tau"], a2_ref, const[0], const[j])
            res.readouts[f"{name}/ratio@{ts}"] = {"outcome": outcome, "detail": str(detail), "ratio": ratio_e,
                                                  "ratio_ref": r_ref, "tau_counts": out["tau"]}
            if outcome == "fail":
                if out["resolved"] and not out["in_window"]:
                    res._mark(name, "inconclusive")
                else:
                    res.fail("C2", f"{name}/ratio@{ts}", str(detail))


def _route2(res, fam, run, refrun, entries, keys, ref, consts, S_h):
    main = main_judged(fam) if refrun == ZERO_RATE_RUN else refrun
    rr2 = ref.runs.get(main, {}).get("route2", {})
    for c in fam.cohorts:
        forms = {}
        try:
            for k in keys:
                forms[k] = cr.route2_form(fam, c, entries[k].series, run)
            g, _ = cr.route2_grid_error(fam, c, entries[keys[2]].series, run)
        except cr.InsufficientResolution as exc:
            res.refusals.append((f"route2 {c['name']}", f"insufficient resolution: {exc}"))
            res._mark(f"route2/{c['name']}", "refused")
            continue
        rel = fam.release_of[c["chain"]]
        a_name = f"int_Q@{rel}/{c['fate']}/g{c['generation']}"
        if a_name not in entries[keys[2]].series:
            a_name = f"int_Q@{rel}/{c['fate']}"
        s_y = float(np.max(np.abs(entries[keys[2]].series[a_name])))
        exported = any(e["row"] == c["row"] for e in fam.exports.values())
        p = min(3, consts["p_oneway"]) if exported else 3
        e_round = cr.route2_e_round(consts["kappa_A"], S_h, fam.n_out, s_y)
        for q in list(c["places"]) + ["total"]:
            name = f"route2/{c['name']}@{q}"
            st, cn = [], []
            for ts in c["ts_s"]:
                (cn if fam.cohort_constant(c, ts, main) else st).append(ts)
            for ts in cn:
                for k in keys:
                    if cr.bits(forms[k][ts][q]) != 0:
                        res.fail("C1", name, f"{k}: route 2 at {ts} s is not +0.0")
            if not st:
                continue
            refs = [rr2.get((c["name"], ts, q)) for ts in st]
            if any(x is None or x["entry"] is None for x in refs):
                res.fail("C0", name, "the reference lacks a route-2 entry")
                continue
            y4 = np.asarray([forms[keys[0]][ts][q] for ts in st])
            y2 = np.asarray([forms[keys[1]][ts][q] for ts in st])
            y1 = np.asarray([forms[keys[2]][ts][q] for ts in st])
            yref = np.asarray([x["entry"]["value"] for x in refs])
            eref = max(x["entry"]["accuracy"] for x in refs)
            d1 = float(np.max(np.abs(y2 - y1)))
            d2 = float(np.max(np.abs(y4 - y2)))
            est = cr.step_estimate(d1, d2, p)
            per = []
            ok = True
            for j, ts in enumerate(st):
                tau = cr.route2_tau(g[ts][q], est, eref, e_round)
                diff = abs(y1[j] - yref[j])
                per.append({"ts": ts, "tau": tau, "diff": diff, "g": g[ts][q], "pass": diff <= tau})
                ok = ok and diff <= tau
            out = {"d1": d1, "d2": d2, "est": est, "e_round": e_round, "e_ref": eref, "p": p, "entries": per,
                   "c2_pass": ok, "status": "judged", "c3_kind": "reported"}
            out.update(cr.c3(d1, d2, p, e_round))
            res.readouts.setdefault(name, {"outcome": "pass"}).update(out)
            _c2_verdict(res, name, out, "reported")


def _c4(res, fam, run, e, k, steps, consts, labelled, partial=False, part=None):
    try:
        results = identities.identities(fam, run, e.series, e.t, steps, consts, labelled=labelled)
    except KeyError as exc:
        res.fail("C4", f"rung {k}", f"an identity reads a series the entry lacks: {exc.args[0]}")
        return
    res.c4[k] = results
    for r in results:
        if r.held:
            res.hold("Q16", f"{k}: {r.name}")
            continue
        if not r.counts:
            continue
        if not r.ok:
            bad = [row for row in r.rows if not row[3]]
            what = f"{k}: {r.name} at {e.t[bad[0][0]]} s, residual {bad[0][1]!r} > bound {bad[0][2]!r}"
            if partial:
                res.hold("Q17", f"C4 on a refused rung's rows: {what}", readout=r.name)
            else:
                res.fail("C4", r.name, what)


def _equal_series(res, label, k, a, b, series, keep, tol=None):
    """Bit for bit over `series` (or within tol(name) for the names it returns a tolerance for), matched by
    output time; `keep(time)` restricts the outputs compared."""
    tb = {t: i for i, t in enumerate(b.t)}
    ok = True
    for name in series:
        if name not in a.series or name not in b.series:
            if name in a.series or name in b.series:
                res.fail(label, name, f"{k}: present in one run only")
                ok = False
            continue
        va, vb = a.series[name], b.series[name]
        pairs = [(i, tb[t]) for i, t in enumerate(a.t) if keep(t) and t in tb]
        if not pairs:
            continue
        ia = np.asarray([p[0] for p in pairs])
        ib = np.asarray([p[1] for p in pairs])
        t_tol = tol(name) if tol else None
        if t_tol is None:
            eq = cr.bit_equal(va[ia], vb[ib])
            if not eq.all():
                j = int(np.nonzero(~eq)[0][0])
                res.fail(label, name, f"{k}: differs at {a.t[ia[j]]} s ({va[ia[j]]!r} against {vb[ib[j]]!r})")
                ok = False
        else:
            d = np.abs(va[ia] - vb[ib])
            if (d > t_tol).any():
                j = int(np.argmax(d))
                res.fail(label, name, f"{k}: departs by {d[j]!r} > rho_R {t_tol!r} at {a.t[ia[j]]} s")
                ok = False
    return ok


def _flag_other_keys(res, label, k, a, b, compare_checks):
    for key in ("definition", "inputs", "steps", "events", "source", "energy_check", "restart", "host_patch"):
        if not cr.json_bit_equal(a.raw.get(key), b.raw.get(key)):
            res.flags.append(f"{label} {k}: {key} differs ({len(cr.json_differences(a.raw.get(key), b.raw.get(key)))} paths)")
    if not compare_checks and not cr.json_bit_equal(a.raw.get("checks"), b.raw.get("checks")):
        res.flags.append(f"{label} {k}: checks differ (flagged, fails nothing)")


# ---------------------------------------------------------------------- support runs
def evaluate_support(fam, run, entries, judged_entries, ref, consts, keys=FIRST_KEYS, q18=None):
    """A support run: its E equality with its judged run, its C4 identities and its C1 entries."""
    role = fam.runs[run]["role"]
    res = RunResult(fam.name, run, keys if role != "restart" else PARTS)
    refrun = fam.reference_run(run)
    labelled = fam.runs[run]["labelled"]
    rkeys = PARTS if role == "restart" else keys
    read = rung_state(res, entries, rkeys)
    if keys != FIRST_KEYS:
        res.confirm.add("Q20")
    series = fam.table_series(run, labelled=labelled)
    h = keys[-1]
    # C1
    for k in read:
        e = entries[k]
        off = fam.index_of[e.t[0]] if e.t else 0
        for name, s in series.items():
            if s.status == "recorded" or name not in e.series and not name.startswith("int_E@"):
                continue
            try:
                vals = engine_values(e, name)
            except KeyError:
                continue
            mask = fam.constant_mask(s, class_run(fam, refrun, s), q18)[off:off + len(e.t)]
            bad = cr.c1(vals, mask)
            if bad:
                what = f"{k}: {name} at {[e.t[i] for i in bad[:5]]} s is not +0.0"
                if e.status != "completed":
                    res.hold("Q17", what, readout=name)
                else:
                    res.fail("C1", name, what)
    # C4
    for k in read:
        e = entries[k]
        if role == "restart":
            span = fam.block["restart"]["checkpoint_s"] if k == "part 1" else fam.horizon
            steps = span / float(h)
        else:
            steps = fam.horizon / float(k)
        _c4(res, fam, run, e, k, steps, consts, labelled, partial=e.status != "completed")
    # The equality
    phys = fam.physical(series)
    if role == "twin":
        for k in keys:
            a, b = entries.get(k), judged_entries.get(k)
            if formable(a) and formable(b):
                _equal_series(res, "E1", k, a, b, phys, lambda t: True)
                res.hold("Q2", f"E1 {k}: the twin's checks as a bit-equal subset of its run's")
                _flag_other_keys(res, "E1", k, a, b, compare_checks=True)
    elif role == "reordered":
        S_h = fam.horizon / float(h)
        res.confirm.add("Q20")
        for k in keys:
            a, b = entries.get(k), judged_entries.get(k)
            if not (formable(a) and formable(b)):
                continue
            _equal_series(res, "E3", k, a, b, phys, lambda t: True)
            labs = {n: s for n, s in series.items() if s.kind in ("label", "removed", "removed_H")}

            def rho(name, b=b, labs=labs):
                s = labs.get(name)
                if s is None:
                    return None
                s_y = float(np.max(np.abs(b.series[s.scale[1]])))
                return consts["kappa_R"] * cr.EPS * S_h * s_y
            _equal_series(res, "E3", k, a, b, labs, lambda t: True, tol=rho)
            _flag_other_keys(res, "E3", k, a, b, compare_checks=False)
    elif role == "restart":
        b = judged_entries.get(h)
        cp = fam.block["restart"]["checkpoint_s"]
        for part, keep in (("part 1", lambda t: t <= cp), ("part 2", lambda t: t >= cp)):
            a = entries.get(part)
            if formable(a) and formable(b):
                _equal_series(res, "E2", part, a, b, series, keep)
                _flag_other_keys(res, "E2", part, a, b, compare_checks=True)
        if formable(entries.get("part 2")) and formable(b):
            res.hold("Q2", "E2: part 2's checks against A's at h")
    return res
