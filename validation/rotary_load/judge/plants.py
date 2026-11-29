"""The plants: the record and mapping plants formed from honest runs (LAWS.md section 11), and every plant's
scoring (CRITERIA.md section 6.3), with the honest run's tolerance at its place, never the planted series' own.

Outcomes: caught, not caught, unscorable. At a place: a named series is caught where it fails its named check
at some entry, not caught where every entry is formed and passes, and unscorable otherwise; the place is not
caught if any named series is not caught, caught if every one is, and unscorable otherwise. A plant is caught
at every place, or not caught at any one, or else unscorable. A plant run with a provenance fault is scored as
it ran: a "not caught" stands, and a catch is unscorable.
"""

from decimal import Decimal
from fractions import Fraction

from . import criteria as C
from . import laws
from .dec import D, U, ZERO, fdec, log2, dstr, is_number, same_time
from .messages import clauses, m1, m2_clause, meets_m1_form, names
from .plantdefs import PLANTS, PLANT_ORDER, ENGINE, engine_named, record_named, record_places
from .registry import HOLDS
from .tables import Val

CAUGHT = "caught"
NOT_CAUGHT = "not caught"
UNSCORABLE = "unscorable"


class PlantedView:
    """An honest run's view with some series or lanes replaced (record plants) or its rows mapped."""

    kind = "plant"

    def __init__(self, base, label, series_fn=None, lanes_fn=None):
        self.base = base
        self.name = base.name
        self.id = "%s [%s]" % (base.id, label)
        self.status = base.status
        self.refusal = base.refusal
        self.refusal_kind = base.refusal_kind
        self.entry = base.entry
        self.series_fn = series_fn or {}
        self.lanes_fn = lanes_fn or {}

    def match(self, t):
        return self.base.match(t)

    def value(self, series, t):
        fn = self.series_fn.get(series)
        if fn is not None:
            return fn(t)
        return self.base.value(series, t)

    def lane(self, name, M):
        fn = self.lanes_fn.get(name)
        if fn is not None:
            return fn(M)
        return self.base.lane(name, M)


class RefSeriesView:
    """P14's planted series, the references' (planted_series), read as a run's rows."""

    kind = "plant"
    status = "completed"
    refusal = None
    refusal_kind = None
    entry = {}

    def __init__(self, name, data):
        self.name = name
        self.id = name
        self.data = data or {}

    def match(self, t):
        return Val("ok", 0)

    def value(self, series, t):
        sd = self.data.get(series)
        if not isinstance(sd, dict):
            return Val("missing")
        for tt, v in zip(sd.get("times_s", []), sd.get("value", [])):
            if is_number(tt) and abs(float(tt) - t) <= 1e-12:
                try:
                    return Val("ok", D(v))
                except (TypeError, ValueError, ArithmeticError):
                    return Val("mistyped")
        return Val("missing")


def _float_val(x):
    return Val("ok", float(x))


class PlantScore:
    def __init__(self, pid):
        self.pid = pid
        self.places = []  # dicts: place, outcome, series outcomes, reasons
        self.outcome = None
        self.request = PLANTS[pid]["request"]

    def add(self, place, outcome, detail=None, series=None):
        self.places.append({"place": place, "outcome": outcome, "detail": detail, "series": series or {}})

    def finish(self):
        outs = [p["outcome"] for p in self.places]
        if not outs:
            self.outcome = UNSCORABLE
        elif NOT_CAUGHT in outs:
            self.outcome = NOT_CAUGHT
        elif all(o == CAUGHT for o in outs):
            self.outcome = CAUGHT
        else:
            self.outcome = UNSCORABLE
        return self

    def as_dict(self):
        return {"plant": self.pid, "request": self.request, "outcome": self.outcome, "places": self.places}


def series_outcome(entries):
    if any(e.outcome == C.FAIL for e in entries):
        return CAUGHT
    if entries and all(e.outcome == C.PASS for e in entries):
        return NOT_CAUGHT
    return UNSCORABLE


def place_outcome(series_map):
    vals = list(series_map.values())
    if not vals:
        return UNSCORABLE
    if NOT_CAUGHT in vals:
        return NOT_CAUGHT
    if all(v == CAUGHT for v in vals):
        return CAUGHT
    return UNSCORABLE


def _provenance(outcome, inst):
    """A plant run with a provenance fault is scored as it ran: a not caught stands, a catch is unscorable."""
    if inst is not None and inst.faults and outcome == CAUGHT:
        return UNSCORABLE
    return outcome


class PlantScorer:
    def __init__(self, J):
        self.J = J  # the judge's context (verdict.Judgement)

    # ----- the honest runs a plant reads -----
    def honest_ok(self, run):
        """The honest instance of a run, or None where it is refused by any route, stopped or missing."""
        if run is None:
            return None
        insts = self.J.tables.of(run.name)
        if len(insts) != 1:
            return None
        inst = insts[0]
        if inst.judge_refused:
            return None
        return inst

    def score_all(self):
        out = {}
        for pid in PLANT_ORDER:
            sc = PlantScore(pid)
            if PLANTS[pid]["kind"] == ENGINE:
                runs = [r for r in self.J.registry.plant_runs() if r.plant == pid]
                for run in runs:
                    self._engine(sc, run)
            else:
                getattr(self, "_" + pid.lower())(sc)
            out[pid] = sc.finish()
        return out

    # ----- engine plants -----
    def _engine(self, sc, prun):
        J = self.J
        place = prun.name
        w = prun.world
        hrun = J.registry.honest_run_for(w, prun.h)
        hinst = self.honest_ok(hrun)
        if hinst is None:
            sc.add(place, UNSCORABLE, "its honest run is refused, stopped or missing")
            return
        insts = J.tables.of(prun.name)
        if not insts:
            sc.add(place, UNSCORABLE, "the plant run is missing")
            return
        results = []
        for inst in insts:
            results.append(self._engine_instance(sc, prun, hrun, inst))
        outs = [r[0] for r in results]
        oc = NOT_CAUGHT if NOT_CAUGHT in outs else (CAUGHT if all(o == CAUGHT for o in outs) else UNSCORABLE)
        sc.add(place, oc, "; ".join(r[1] for r in results if r[1]), results[0][2] if results else None)

    def _engine_instance(self, sc, prun, hrun, inst):
        J = self.J
        if inst.hard is not None:
            return UNSCORABLE, "nothing judged (%s)" % inst.hard, None
        if inst.unscorable:
            return UNSCORABLE, "; ".join(inst.unscorable), None
        spec = PLANTS[prun.plant]
        if inst.status != "completed":
            oc, det = self._stop_path(prun, inst, spec["stop_roles"])
            return _provenance(oc, inst), det, None
        smap = {}
        nonfinite = False
        for check, series, cls in engine_named(prun.plant, prun.world):
            ents = self._named_entries(prun, hrun, inst, check, series)
            smap[series] = series_outcome(ents)
            nonfinite = nonfinite or any(e.outcome == C.NOT_FORMED and e.detail and "non-finite" in e.detail
                                         for e in ents)
        oc = place_outcome(smap)
        if nonfinite and oc == CAUGHT:
            # CRITERIA.md 6.3: an engine plant run with a non-finite named entry is unscorable (a "not caught"
            # by another named series stands, the strict side).
            return UNSCORABLE, "a non-finite named entry", smap
        return _provenance(oc, inst), None, smap

    def _named_entries(self, prun, hrun, view, check, series):
        J = self.J
        w = prun.world
        ref = J.ref_for(w)
        if check in ("C3.1", "C5.1"):
            ht = J.held_tol(w)
            ents = C.score_rotor_entries(view, hrun, ref, J.consts, ht, series_filter=[series])
            return [e for e in ents if e.cls == "R"]
        if check == "C4.1":
            return [self.one_step_S(w, series, view, hrun)]
        if check == "C4.2":
            ents = C.score_identities(view, hrun, ref, J.consts, which_list=[series])
            return ents
        raise KeyError(check)

    def one_step_S(self, w, series, view, hrun):
        """A plant on a class-S check at one step fails where max over the compared times of |y_p - y_ref|
        exceeds the honest tau of the same series at h3: the retry's tau' where that entry owed the retry, the
        first triple's otherwise. No order is formed."""
        J = self.J
        tau = J.honest_tau(w, series)
        ref = J.ref_for(w)
        if tau is None or ref is None:
            return C.Entry("C4.1", view.name, series, None, "S", C.NOT_FORMED, detail="the honest tau is not formed")
        worst = ZERO
        bad = None
        n = 0
        for tf, _ in C.compared_times(w, series, [hrun]):
            x, b = C.get_value(view, series, tf)
            e = ref.entry(w.name, series, tf)
            if b or e is None:
                bad = b[1] if b else "no reference value"
                continue
            n += 1
            worst = max(worst, abs(D(x) - e[1]))
        if n == 0:
            return C.Entry("C4.1", view.name, series, None, "S", C.NOT_FORMED, detail=bad)
        oc = C.FAIL if worst > tau else (C.PASS if bad is None else C.NOT_FORMED)
        return C.Entry("C4.1", view.name, series, None, "S", oc, stat=worst, tol=tau, detail=bad)

    def _stop_path(self, prun, inst, stop_roles):
        J = self.J
        units = J.strings.ledger_units
        msg = inst.refusal.get("message") if isinstance(inst.refusal, dict) else None
        kind = inst.refusal_kind
        is_stop = kind == "check" or meets_m1_form(msg, units)
        if not is_stop:
            return UNSCORABLE, "refused, kind %s, with a message that does not meet M1's form" % kind
        row = {J.strings.role_ledger(r): r for r in stop_roles}
        named = names(msg, units)
        if not (named & set(row)):
            if named:
                return UNSCORABLE, "stopped by a check its row does not name (%s)" % ", ".join(sorted(named))
            return NOT_CAUGHT, "refused check, naming no ledger of the note (fails M1)"
        ok, rows = m1(msg, units, set(row))
        if not ok:
            return NOT_CAUGHT, "M1 fails on a row clause"
        ref = J.ref_for(prun.world)
        if ref is None:
            return UNSCORABLE, "M2 needs the reference, which is refused"
        t_stop = inst.refusal.get("time_s")
        if not is_number(t_stop):
            return UNSCORABLE, "M2 unformed: no time_s"
        q = Fraction(float(t_stop)) / prun.h
        n = round(q)
        if abs(float(t_stop) - float(n * prun.h)) > 1e-12 or n < 1:
            return UNSCORABLE, "M2 unformed: t_stop is not a step time of the run"
        details = []
        for c in rows:
            role = row[c.ledger]
            rep = ref.reported(prun.plant, prun.name, role)
            if rep is None:
                return UNSCORABLE, "M2 unformed: no R_p for %s" % role
            idx = [i for i, t in enumerate(rep["times"]) if abs(t - float(t_stop)) <= 1e-12]
            if not idx:
                return UNSCORABLE, "M2 unformed: R_p not published at t_stop"
            i = idx[0]
            tau_r = rep["truncation"][i] if prun.world.arm == 4 else ZERO
            holds, dist, allow = m2_clause(c, rep["residual"][i], n, rep["scale"][i], tau_r)
            details.append("%s: |%s| distance %s, allowance %s" % (c.ledger, c.residual_str, dstr(dist), dstr(allow)))
            if not holds:
                return NOT_CAUGHT, "M2 fails on %s (%s)" % (c.ledger, details[-1])
        return CAUGHT, "stopped; M1 and M2 hold: " + "; ".join(details)

    # ----- record and mapping plants -----
    def _places(self, pid):
        J = self.J
        return record_places(J.registry, J.mode, J.plant_rows(), J.places)[pid]

    def _honest(self, wname, step):
        J = self.J
        w = J.registry.worlds.get(wname)
        if w is None:
            return None, None, None
        run = J.registry.honest_run_for(w, step) if step not in (None, "triple") else (
            J.registry.judged_runs_of_world(w)[0] if J.registry.judged_runs_of_world(w) else None)
        return w, run, self.honest_ok(run)

    def _record_rotor(self, sc, pid, make_view, score):
        for wname, step in self._places(pid):
            w, run, inst = self._honest(wname, step)
            place = "%s %s" % (wname, float(step) if isinstance(step, Fraction) else step)
            if inst is None:
                sc.add(place, UNSCORABLE, "its honest run is refused, stopped or missing")
                continue
            view = make_view(w, run, inst)
            smap = score(w, run, view)
            sc.add(place, place_outcome(smap), None, smap)

    def _p10(self, sc):
        def make(w, run, inst):
            outs = [t for _, t in run.outputs()]

            def shift(series):
                def fn(t):
                    i = min(range(len(outs)), key=lambda k: abs(outs[k] - t))
                    if i + 1 < len(outs):
                        return inst.value(series, outs[i + 1])
                    return inst.value(series, t)
                return fn
            return PlantedView(inst, "P10", {s: shift(s) for s in w.series})

        def score(w, run, view):
            ref = self.J.ref_for(w)
            ht = self.J.held_tol(w) if w.arm in (3, 5) else None
            smap = {}
            for check, series, cls in record_named("P10", w):
                ents = C.score_rotor_entries(view, run, ref, self.J.consts, ht, series_filter=[series])
                ents = [e for e in ents if e.cls == "E"]
                smap[series] = series_outcome(ents)
            return smap
        self._record_rotor(sc, "P10", make, score)

    def _pool_record(self, sc, pid, series_fn_maker):
        def make(w, run, inst):
            return PlantedView(inst, pid, series_fn_maker(w, run, inst))

        def score(w, run, view):
            smap = {}
            for check, series, cls in record_named(pid, w):
                ents = self._named_entries_record(w, run, view, check, series)
                smap[series] = series_outcome(ents)
            return smap
        self._record_rotor(sc, pid, make, score)

    def _named_entries_record(self, w, run, view, check, series):
        J = self.J
        if check == "C4.1":
            return [self.one_step_S(w, series, view, run)]
        if check == "C4.2":
            return C.score_identities(view, run, J.ref_for(w), J.consts, which_list=[series])
        raise KeyError(check)

    def _p11(self, sc):
        def fns(w, run, inst):
            return {"n_P": lambda t: inst.value("n_P", 0.0)}
        self._pool_record(sc, "P11", fns)

    def _p12(self, sc):
        def fns(w, run, inst):
            k = w.Theta * laws.N_F / D(w.N_r)

            def theta(t):
                v = inst.value("forward", t)
                return _float_val(k * D(v.v)) if v.ok else v
            return {"theta": theta}
        self._pool_record(sc, "P12", fns)

    def _p13(self, sc):
        def fns(w, run, inst):
            def dh(t):
                v = inst.value("drag_heat", t)
                return _float_val(D(v.v) / 2) if v.ok else v
            return {"drag_heat": dh}
        self._pool_record(sc, "P13", fns)

    def _p14(self, sc):
        J = self.J
        for wname, _ in self._places("P14"):
            w = J.registry.worlds.get(wname)
            place = "%s triple" % wname
            if w is None:
                sc.add(place, UNSCORABLE, "no such world")
                continue
            triple = J.registry.triple(w)
            insts = [self.honest_ok(r) for r in triple]
            ref = J.ref_for(w)
            if len(triple) != 3 or any(i is None for i in insts):
                sc.add(place, UNSCORABLE, "an honest run of the triple is refused, stopped or missing")
                continue
            if ref is None:
                sc.add(place, UNSCORABLE, "the reference is refused")
                continue
            views = [RefSeriesView("P14 %s h=%s" % (wname, float(r.h)), ref.planted("P14", wname, r.h))
                     for r in triple]
            smap = {}
            details = {}
            for check, series, cls in record_named("P14", w):
                tau = J.honest_tau(w, series)
                if tau is None:
                    smap[series] = UNSCORABLE
                    continue
                res = C.s_rule(w, series, views, triple, ref, J.consts)
                if res.err is None:
                    smap[series] = UNSCORABLE
                    continue
                by_error = res.err > tau
                by_order = res.order == "resolved" and not (C.ORDER_LO <= res.q <= C.ORDER_HI)
                details[series] = {"error_h3": dstr(res.err), "honest_tau": dstr(tau), "planted_order": dstr(res.q),
                                   "order": res.order}
                if by_error and by_order:
                    smap[series] = CAUGHT
                elif res.partial:
                    smap[series] = UNSCORABLE
                else:
                    smap[series] = NOT_CAUGHT
            sc.add(place, place_outcome(smap), details, smap)

    def _p15(self, sc):
        def make(w, run, inst):
            ivs = w.lock_intervals()

            def theta(t):
                tf = run.output_literal(t)
                if tf is None:
                    return inst.value("theta", t)
                for tl, tu in ivs:
                    if tl < tf <= tu:
                        v0 = inst.value("theta", float(tl))
                        if not v0.ok:
                            return v0
                        return _float_val(D(v0.v) + Decimal(2) ** -20 * w.Theta * fdec(tf - tl))
                return inst.value("theta", t)
            return PlantedView(inst, "P15", {"theta": theta})

        def score(w, run, view):
            ents = [e for e in C.score_lock(view, run) if e.readout == "lock theta"]
            return {"theta": series_outcome(ents)}
        self._record_rotor(sc, "P15", make, score)

    def _p16(self, sc):
        J = self.J
        for wname, step in self._places("P16"):
            w = J.registry.worlds.get(wname)
            place = "%s %s restart" % (wname, float(step) if isinstance(step, Fraction) else step)
            rruns = [r for r in J.registry.runs.values() if r.world is w and r.restart_time is not None
                     and (not isinstance(step, Fraction) or same_time(r.h, step))]
            if not rruns:
                sc.add(place, UNSCORABLE, "no restart run")
                continue
            rrun = rruns[0]
            twin = J.registry.twin_of(rrun)
            ri, ti = self.honest_ok(rrun), self.honest_ok(twin)
            if ri is None or ti is None:
                sc.add(place, UNSCORABLE, "the restart or its twin is refused, stopped or missing")
                continue
            ents = C.score_restart(PlantedView(ri, "P16"), ti, rrun, twin.name, series_filter=["theta"], shift=1)
            sc.add(place, place_outcome({"theta": series_outcome(ents)}), None, {"theta": series_outcome(ents)})

    def _p17(self, sc):
        def make(w, run, inst):
            levels = [abs(D(v)) for _, _, v in w.torque.entries]
            tau_high = max(levels)
            add = fdec(run.h) * tau_high / w.gamma
            segs = w.zero_torque_segments()
            outs = run.outputs()

            def theta(t):
                tf = run.output_literal(t)
                if tf is None:
                    return inst.value("theta", t)
                for s in segs:
                    inside = [f for f, _ in outs if s.start <= f <= s.end]
                    if len(inside) >= 1 and tf in inside and tf != inside[0]:
                        v = inst.value("theta", t)
                        return _float_val(D(v.v) + add) if v.ok else v
                return inst.value("theta", t)
            return PlantedView(inst, "P17", {"theta": theta})

        def score(w, run, view):
            ents = C.score_zero_segments(view, run, series_filter=("theta",))
            return {"theta": series_outcome(ents)}
        self._record_rotor(sc, "P17", make, score)

    def _register_record(self, sc, pid, lanes_maker, scorer):
        for wname, _ in self._places(pid):
            w, run, inst = self._honest(wname, None)
            if inst is None:
                sc.add(wname, UNSCORABLE, "its honest run is refused, stopped or missing")
                continue
            view = PlantedView(inst, pid, lanes_fn=lanes_maker(w, run, inst))
            smap = {}
            for check, series, cls in record_named(pid, w):
                ents = scorer(view, run, (series,))
                smap[series] = series_outcome(ents)
            sc.add(wname, place_outcome(smap), None, smap)

    def _p18(self, sc):
        def lanes(w, run, inst):
            def plus(M):
                f = inst.lane("forward", M)
                return f
            def minus(M):
                f = inst.lane("forward", M)
                return Val("ok", [-x for x in f.v]) if f.ok else f
            return {"supplied_drive_hi": plus, "supplied_load_lo": plus, "supplied_drive_lo": minus,
                    "supplied_load_hi": minus}
        self._register_record(sc, "P18", lanes, lambda v, r, a: C.score_register_E(v, r, arrays=a))

    def _p19(self, sc):
        def lanes(w, run, inst):
            def final(M):
                s = inst.lane("start", M)
                f = inst.lane("forward", M)
                if not (s.ok and f.ok):
                    return s if not s.ok else f
                return Val("ok", [(int(a) + int(b)) % w.states for a, b in zip(s.v, f.v)])
            return {"final": final}
        self._register_record(sc, "P19", lanes, lambda v, r, a: C.score_register_E(v, r, arrays=a))

    def _p20(self, sc):
        def lanes(w, run, inst):
            def book(M):
                f = inst.lane("forward", M)
                r = inst.lane("reverse", M)
                if not (f.ok and r.ok):
                    return f if not f.ok else r
                return Val("ok", [float(w.A * (D(a) - D(b))) for a, b in zip(f.v, r.v)])
            return {"reservoir_work": book, "heat": book}
        self._register_record(sc, "P20", lanes, lambda v, r, a: C.score_register_R(v, r, arrays=a))

    def _p21(self, sc):
        """Each register world's lanes read against the next world's reference. The order is A - w
        descending (the registered G6a, G6b, G6c: +2, 0, -2), ties by name, and the last reads the first."""
        J = self.J
        places = [w for w, _ in self._places("P21")]
        worlds = [J.registry.worlds[n] for n in places if n in J.registry.worlds]
        order = sorted(worlds, key=lambda w: (-w.affinity, w.name))
        for i, w in enumerate(order):
            nxt = order[(i + 1) % len(order)]
            run = J.registry.judged_runs_of_world(w)
            inst = self.honest_ok(run[0] if run else None)
            ref = J.ref_for(nxt)
            if inst is None or ref is None or len(order) < 2:
                sc.add(w.name, UNSCORABLE, "its honest run or the next world's reference is not there")
                continue
            counts, bad = C.lane_counts(inst, w.M)
            regref = ref.reg(nxt.name)
            if counts is None or regref is None:
                sc.add(w.name, UNSCORABLE, "the counts or the next world's register block are not formed")
                continue
            # Against the next world's reference: its mu+- and its affinity, the ratio's expected value there.
            z = C.register_stats(counts[0], counts[1], regref, regref["affinity"])["z_L"]
            oc = CAUGHT if (z is not None and abs(z) > C.Z_FAIL) else NOT_CAUGHT
            sc.add(w.name, oc, {"against": nxt.name, "z_L": dstr(z)}, {"ratio": oc})
