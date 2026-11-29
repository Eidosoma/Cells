"""The criteria of CRITERIA.md section 3: C3 (R, E, D), C4 (S, the run's own rows, E, D), C5 (R, E, D),
C6 (E, R, Z, D), and class S's rule (section 3.3), each as entries with their statistic and tolerance.

Every criterion function takes a *view* of a run (an Instance of the tables, or a planted view that the
plants module forms from one), so that a plant is scored with its honest run's tolerance by the same code.
"""

import math
from decimal import Decimal
from fractions import Fraction

from . import laws
from .dec import D, U, ZERO, ONE, fdec, frac, is_number, is_zero_either_sign, same_bits, log2, dstr
from .messages import meets_m1_form
from .registry import ACCUM, HOLDS

PASS = "pass"
FAIL = "fail"
INCONC = "inconclusive"
REFUSED = "refused"  # a refused readout
NOT_FORMED = "not formed"  # needs a refused or missing reference, or a run that is not there

ORDER_LO = Decimal("1.5")
ORDER_HI = Decimal("2.5")
Z_PASS = Decimal("4.5")
Z_FAIL = Decimal("6")


class Entry:
    __slots__ = ("crit", "run", "inst", "owner", "readout", "time", "cls", "outcome", "stat", "tol", "q",
                 "factor", "z", "detail", "owed")

    def __init__(self, crit, run, readout, time, cls, outcome, stat=None, tol=None, q=None, factor=None, z=None,
                 detail=None, inst=None, owner=None):
        self.crit = crit
        self.run = run
        self.inst = inst
        self.owner = owner or run
        self.readout = readout
        self.time = time
        self.cls = cls
        self.outcome = outcome
        self.stat = stat
        self.tol = tol
        self.q = q
        self.factor = factor
        self.z = z
        self.detail = detail
        self.owed = False

    def as_dict(self):
        ratio = None
        if self.stat is not None and self.tol is not None and self.tol != 0:
            ratio = dstr(self.stat / self.tol)
        return {"criterion": self.crit, "run": self.run, "instance": self.inst, "owner": self.owner,
                "readout": self.readout, "time_s": self.time, "class": self.cls, "outcome": self.outcome,
                "statistic": dstr(self.stat), "tolerance": dstr(self.tol), "ratio": ratio, "q": dstr(self.q),
                "factor": dstr(self.factor), "z": dstr(self.z), "detail": self.detail, "owed_retry": self.owed}


def _t(tf):
    return float(tf)


# ------------------------------------------------------------------ values

def get_value(view, series, tf):
    """(value, None) or (None, (outcome, reason)) for a judged leaf of a view at a registered output."""
    val = view.value(series, _t(tf))
    if val.ok:
        return val.v, None
    if val.state == "nonfinite":
        if view.kind == "plant":
            return None, (NOT_FORMED, "a non-finite named entry (the plant is unscorable there)")
        if view.status == "completed":
            return None, (FAIL, "a non-finite value where a finite one is registered")
        return None, (REFUSED, "non-finite in a refused run's kept rows")
    return None, (REFUSED, "readout %s" % val.state)


# ------------------------------------------------------------------ tolerances of arms 3 and 5

class HeldTolerance:
    """e_y(t) of CRITERIA.md section 1 for a world of arms 3 and 5: the judge's E_y,k, formed from the root
    quantities of each torque segment and the filed constants (or the ceilings)."""

    def __init__(self, world, ref, consts):
        self.world = world
        self.ref = ref
        self.segs = ref.case_segments(world.name)
        self.ej = []
        self.Ey = []
        for q in self.segs:
            if world.turned:
                ej = laws.e_j(consts, abs(q["j_free"]) * q["f_prime"], abs(q["j_star"]), q["j_plus"], q["j_minus"])
                ebar = q["ebar_judge"]
                ey = {}
                for s in world.series:
                    coeffs, _ = laws.rate_error_coefficients(s, world, q, q["torque"], ebar)
                    ey[s] = laws.E_y(coeffs, ej, consts)
            else:
                ej = ZERO
                ey = {s: ZERO for s in world.series}
            self.ej.append(ej)
            self.Ey.append(ey)

    def e_y(self, series, tf, S, acc, scale, yref):
        w = self.world
        if series == "omega":
            k = w.segment_at(tf, merged=False).index
            th = w.Theta * self.ej[k] if w.turned else ZERO
            return th + 8 * U * abs(yref) + acc
        tot = ZERO
        for k, ts in enumerate(w.torque_segments):
            ov = ts.overlap(tf)
            if ov:
                tot += fdec(ov) * self.Ey[k][series]
        return tot + 32 * (S + 1) * U * scale + acc


def ej_from(consts, mag):
    """e_j from four magnitudes {j_free_fprime, j_star, j_plus, j_minus} (arm 4's start and max)."""
    return laws.e_j(consts, mag["j_free_fprime"], mag["j_star"], mag["j_plus"], mag["j_minus"])


# ------------------------------------------------------------------ rotor runs: E, R and the starts

def zero_crit(arm):
    return {3: "C3.2", 4: "C4.3", 5: "C5.2"}[arm]


def r_crit(arm):
    return {3: "C3.1", 5: "C5.1", 4: "C4.2"}[arm]


def score_rotor_entries(view, run, ref, consts, held_tol=None, series_filter=None):
    """Every E entry of a rotor run (by SPEC.md section 4's rule), every R entry of arms 3 and 5, and arm 4's
    starts at t = 0 (C4.2). Arm 4's S entries are formed per world (score_S)."""
    w = run.world
    out = []
    for s in w.series:
        if series_filter is not None and s not in series_filter:
            continue
        for tf, traw in run.outputs():
            cls = w.entry_class(s, tf)
            if cls == "S":
                continue
            if cls == "E":
                crit = zero_crit(w.arm)
                v, bad = get_value(view, s, tf)
                if bad:
                    out.append(Entry(crit, view.name, s, _t(tf), "E", bad[0], detail=bad[1], inst=view.id))
                    continue
                ok = is_zero_either_sign(v)
                out.append(Entry(crit, view.name, s, _t(tf), "E", PASS if ok else FAIL, stat=abs(D(v)),
                                 tol=ZERO, detail=None if ok else "not zero", inst=view.id))
                continue
            # class R
            if w.arm == 4:
                out.append(_start_entry(view, run, ref, consts, s, tf))
                continue
            crit = r_crit(w.arm)
            v, bad = get_value(view, s, tf)
            if bad:
                out.append(Entry(crit, view.name, s, _t(tf), "R", bad[0], detail=bad[1], inst=view.id))
                continue
            if ref is None or held_tol is None:
                out.append(Entry(crit, view.name, s, _t(tf), "R", NOT_FORMED, detail="the reference is refused",
                                 inst=view.id))
                continue
            e = ref.entry(w.name, s, tf)
            if e is None:
                out.append(Entry(crit, view.name, s, _t(tf), "R", NOT_FORMED, detail="no reference value",
                                 inst=view.id))
                continue
            _, yref, acc, scale = e
            S = run.S(tf)
            tol = held_tol.e_y(s, tf, S, acc, scale, yref)
            d = abs(D(v) - yref)
            out.append(Entry(crit, view.name, s, _t(tf), "R", PASS if d <= tol else FAIL, stat=d, tol=tol,
                             inst=view.id))
    return out


def _start_entry(view, run, ref, consts, s, tf):
    """C4.2's starts at t = 0: n_P and n_N against the declared amounts within 4 u, V_PN against V0 within
    10**-6 mV, and omega against omega*(0) within e_omega (with e_j at t = 0 from the reference's `start`)."""
    w = run.world
    v, bad = get_value(view, s, tf)
    if bad:
        return Entry("C4.2", view.name, "start " + s, _t(tf), "R", bad[0], detail=bad[1], inst=view.id)
    dv = D(v)
    if s in ("n_P", "n_N"):
        n0 = w.nP0 if s == "n_P" else w.nN0
        tol = 4 * U * n0
        d = abs(dv - n0)
    elif s == "V_PN":
        tol = Decimal("1e-6")
        d = abs(dv - w.V0)
    elif s == "omega":
        if ref is None:
            return Entry("C4.2", view.name, "start omega", _t(tf), "R", NOT_FORMED,
                         detail="the reference is refused", inst=view.id)
        e = ref.entry(w.name, s, tf)
        case = ref.case(w.name)
        if e is None or case is None or case.get("start") is None:
            return Entry("C4.2", view.name, "start omega", _t(tf), "R", NOT_FORMED, detail="no reference value",
                         inst=view.id)
        _, yref, acc, _ = e
        ej0 = ej_from(consts, case["start"])
        tol = w.Theta * ej0 + 8 * U * abs(yref) + acc
        d = abs(dv - yref)
    else:
        return Entry("C4.2", view.name, "start " + s, _t(tf), "R", NOT_FORMED, detail="not a start",
                     inst=view.id)
    return Entry("C4.2", view.name, "start " + s, _t(tf), "R", PASS if d <= tol else FAIL, stat=d, tol=tol,
                 inst=view.id)


# ------------------------------------------------------------------ C4.2: the run's own rows

def identity_terms(view, run, tf, which):
    """The identity's residual at an output, from the view's own rows; (residual, None) or (None, bad)."""
    w = run.world
    if which == "material":
        # n_P + n_N - n_P(0) - n_N(0), with n_P(0) and n_N(0) the run's own row at t = 0.
        vals = []
        for series, t in (("n_P", tf), ("n_N", tf), ("n_P", Fraction(0)), ("n_N", Fraction(0))):
            v, bad = get_value(view, series, t)
            if bad:
                return None, bad
            vals.append(D(v))
        return vals[0] + vals[1] - vals[2] - vals[3], None
    if which == "turns":
        th, bad = get_value(view, "theta", tf)
        if bad:
            return None, bad
        nN, bad = get_value(view, "n_N", tf)
        if bad:
            return None, bad
        nN0, bad = get_value(view, "n_N", Fraction(0))
        if bad:
            return None, bad
        return D(th) - w.Theta * (laws.N_F / D(w.N_r)) * (D(nN) - D(nN0)), None
    if which == "rotor_energy":
        vals = {}
        for s in ("population_work", "external_work", "drag_heat"):
            v, bad = get_value(view, s, tf)
            if bad:
                return None, bad
            vals[s] = D(v)
        return vals["population_work"] + vals["external_work"] - vals["drag_heat"], None
    raise KeyError(which)


def identity_bound(run, tf, which, ref, consts):
    """C4.2's bounds: K4 (S + 1) u times the scales, and the solve's share 2 Theta e_j,max t (turns) or
    2 N_r k_BT w_max e_j,max t x 10**-9 (the rotor's energy). None where the reference is needed and refused."""
    w = run.world
    S = run.S(tf)
    K4 = consts.K4
    if which == "material":
        return K4 * (S + 1) * U * (w.nP0 + w.nN0)
    if ref is None:
        return None
    case = ref.case(w.name)
    if case is None or case.get("max") is None:
        return None

    def scale(s):
        e = ref.entry(w.name, s, tf)
        return e[3] if e is not None else None

    mx = case["max"]
    ejm = ej_from(consts, mx)
    t = fdec(tf)
    if which == "turns":
        sth = scale("theta")
        if sth is None:
            return None
        return (K4 * (S + 1) * U * (sth + w.Theta * (laws.N_F / D(w.N_r)) * (w.nN0 + mx["m_variation"]))
                + 2 * w.Theta * ejm * t)
    if which == "rotor_energy":
        sc = [scale(s) for s in ("population_work", "external_work", "drag_heat")]
        if any(x is None for x in sc):
            return None
        return K4 * (S + 1) * U * sum(sc) + 2 * D(w.N_r) * w.kBT * mx["w"] * ejm * t * laws.NANO
    raise KeyError(which)


def score_identities(view, run, ref, consts, which_list=("material", "turns", "rotor_energy")):
    out = []
    for tf, _ in run.outputs():
        for which in which_list:
            res, bad = identity_terms(view, run, tf, which)
            if bad:
                out.append(Entry("C4.2", view.name, which, _t(tf), "R", bad[0], detail=bad[1], inst=view.id))
                continue
            bnd = identity_bound(run, tf, which, ref, consts)
            if bnd is None:
                out.append(Entry("C4.2", view.name, which, _t(tf), "R", NOT_FORMED,
                                 detail="needs the reference's scales and maxima", inst=view.id))
                continue
            d = abs(res)
            out.append(Entry("C4.2", view.name, which, _t(tf), "R", PASS if d <= bnd else FAIL, stat=d, tol=bnd,
                             inst=view.id))
    return out


# ------------------------------------------------------------------ C4.3: the lock and the restart

def score_lock(view, run):
    """At every output t with t_lock < t <= t_unlock, every series but omega equals its value at t_lock bit
    for bit (CRITERIA.md section 3.2)."""
    w = run.world
    out = []
    outs = run.outputs()
    for tl, tu in w.lock_intervals():
        for s in w.series:
            if s == "omega":
                continue
            v0, bad0 = get_value(view, s, tl)
            for tf, _ in outs:
                if not (tl < tf <= tu):
                    continue
                if bad0:
                    out.append(Entry("C4.3", view.name, "lock " + s, _t(tf), "E", bad0[0],
                                     detail="the lock's first row: " + bad0[1], inst=view.id))
                    continue
                v, bad = get_value(view, s, tf)
                if bad:
                    out.append(Entry("C4.3", view.name, "lock " + s, _t(tf), "E", bad[0], detail=bad[1],
                                     inst=view.id))
                    continue
                ok = same_bits(v, v0)
                out.append(Entry("C4.3", view.name, "lock " + s, _t(tf), "E", PASS if ok else FAIL,
                                 detail=None if ok else "moves inside the lock", inst=view.id))
    return out


def score_restart(rview, tview, rrun, owner, series_filter=None, shift=0):
    """The restart against its twin: every series at every registered output from the restart's time, bit for
    bit. Reading 2, item 2: the restart run's t starts at its restart time where that time is an output (W4a's
    2.0 s), so that row is registered and counts; a registered output missing on either side is a refused
    readout. shift=1 reads the restart's rows against the twin's next output (P16)."""
    w = rrun.world
    out = []
    outs = [(tf, t) for tf, t in rrun.outputs() if tf >= rrun.restart_time]
    compared = 0
    for s in w.series:
        if series_filter is not None and s not in series_filter:
            continue
        for i, (tf, t) in enumerate(outs):
            j = i + shift
            if j >= len(outs):
                continue
            tf2 = outs[j][0]
            a, bad = get_value(rview, s, tf)
            b, badb = get_value(tview, s, tf2)
            if bad or badb:
                # A registered output missing on either side is a refused readout; a non-finite value in a
                # completed honest run fails.
                why = bad or badb
                out.append(Entry("C4.3", owner, "restart " + s, _t(tf), "E", why[0], detail="restart: " + why[1],
                                 inst=rview.id))
                continue
            compared += 1
            ok = same_bits(a, b)
            out.append(Entry("C4.3", owner, "restart " + s, _t(tf), "E", PASS if ok else FAIL,
                             detail=None if ok else "the restart departs from its twin", inst=rview.id))
    if compared == 0:
        out.append(Entry("C4.3", owner, "restart", None, "E", REFUSED, detail="a twin compared at no output",
                         inst=rview.id))
    return out


# ------------------------------------------------------------------ C5.2: a free rotor's zero-torque segments

def score_zero_segments(view, run, series_filter=("theta", "drag_heat", "external_work")):
    w = run.world
    out = []
    outs = run.outputs()
    for seg in w.zero_torque_segments():
        inside = [(tf, t) for tf, t in outs if seg.start <= tf <= seg.end]
        if len(inside) < 2:
            continue
        t0 = inside[0][0]
        for s in series_filter:
            v0, bad0 = get_value(view, s, t0)
            for tf, _ in inside[1:]:
                if bad0:
                    out.append(Entry("C5.2", view.name, "segment " + s, _t(tf), "E", bad0[0],
                                     detail="the segment's first output: " + bad0[1], inst=view.id))
                    continue
                v, bad = get_value(view, s, tf)
                if bad:
                    out.append(Entry("C5.2", view.name, "segment " + s, _t(tf), "E", bad[0], detail=bad[1],
                                     inst=view.id))
                    continue
                ok = same_bits(v, v0)
                out.append(Entry("C5.2", view.name, "segment " + s, _t(tf), "E", PASS if ok else FAIL,
                                 detail=None if ok else "moves in a zero-torque segment", inst=view.id))
    return out


# ------------------------------------------------------------------ class S (CRITERIA.md section 3.3)

class SResult:
    def __init__(self):
        self.outcome = None
        self.tau = None
        self.err = None
        self.est = None
        self.d1 = None
        self.d2 = None
        self.q = None
        self.order = None  # resolved, unresolved, one-sided
        self.e_round = None
        self.times = []
        self.partial = False
        self.detail = None
        self.owed = False
        self.factor = None


def compared_times(world, series, runs):
    """The world's compare times at which the series' class is S and that are outputs of every run."""
    out = []
    for tf, t in world.compare:
        if world.entry_class(series, tf) != "S":
            continue
        if all(r.divides(tf) for r in runs):
            out.append((tf, t))
    return out


def s_rule(world, series, views, runs, ref, consts):
    """The S rule on a triple (coarsest first): d2 = max|y2 - y1|, d1 = max|y3 - y2|, est = max(d1/3, d2/12),
    tau = 3 est + a_min + e_round, e_round = K4 (S3 + 1) u s_y(t_last). Returns SResult."""
    r = SResult()
    times = compared_times(world, series, runs)
    vals = []
    used = []
    fail_nonfinite = None
    for tf, _ in times:
        row = []
        ok = True
        for v in views:
            x, bad = get_value(v, series, tf)
            if bad:
                ok = False
                if bad[0] == FAIL:
                    fail_nonfinite = bad[1]
                break
            row.append(D(x))
        e = ref.entry(world.name, series, tf) if ref is not None else None
        if not ok or e is None:
            r.partial = True
            continue
        vals.append((tf, row, e))
        used.append(tf)
    r.times = used
    if fail_nonfinite:
        r.outcome = FAIL
        r.detail = fail_nonfinite
        return r
    if not vals:
        r.outcome = NOT_FORMED if ref is None else REFUSED
        r.detail = "no compared time formed"
        return r
    d2 = max(abs(row[1] - row[0]) for _, row, _ in vals)
    d1 = max(abs(row[2] - row[1]) for _, row, _ in vals)
    est = max(d1 / 3, d2 / 12)
    a_min = min(e[2] for _, _, e in vals)
    t_last = vals[-1][0]
    S3 = runs[2].S(t_last)
    s_last = vals[-1][2][3]
    e_round = consts.K4 * (S3 + 1) * U * s_last
    tau = 3 * est + a_min + e_round
    err = max(abs(row[2] - e[1]) for _, row, e in vals)
    r.d1, r.d2, r.est, r.tau, r.err, r.e_round = d1, d2, est, tau, err, e_round
    r.factor = (3 * est / err) if err != 0 else None
    big1 = d1 > 10 * e_round
    big2 = d2 > 10 * e_round
    if big1 and big2:
        r.order = "resolved"
        r.q = log2(d2 / d1)
        inside = ORDER_LO <= r.q <= ORDER_HI
        if inside:
            r.outcome = PASS if err <= tau else FAIL
        else:
            r.outcome = INCONC
            r.owed = True
            r.detail = "inconclusive by order"
    elif not big1 and not big2:
        r.order = "unresolved"
        r.outcome = PASS if err <= tau else FAIL
    else:
        r.order = "one-sided"
        if err <= tau:
            r.outcome = INCONC
            r.owed = True
            r.detail = "inconclusive by order (one difference at rounding)"
        else:
            r.outcome = FAIL
    if r.partial and r.outcome == PASS:
        r.outcome = INCONC
        r.owed = False
        r.detail = "formed over fewer than every compared time (a refused readout)"
    return r


def dropped_coarse(world, series, view1, run1, h1, h4, tau_p, ref):
    """After a retry, the coarse run that the retry drops: at every compared time |y_h1 - y_ref| <=
    (h1/h4)^(5/2) tau'. Returns (ok, worst, bound, detail)."""
    bound = (fdec(h1 / h4) ** Decimal("2.5")) * tau_p
    worst = ZERO
    detail = None
    for tf, _ in compared_times(world, series, [run1]):
        x, bad = get_value(view1, series, tf)
        e = ref.entry(world.name, series, tf)
        if bad or e is None:
            if bad and bad[0] == FAIL:
                return False, None, bound, bad[1]
            detail = "a refused readout in the dropped run"
            continue
        worst = max(worst, abs(D(x) - e[1]))
    return worst <= bound, worst, bound, detail


# ------------------------------------------------------------------ D (sections 3.7 and 3.6's last rule)

def stop_state(view, ledger_units):
    """completed, stopped (kind check, or a message meeting M1's form), or refused."""
    if view.status == "completed":
        return "completed"
    msg = view.refusal.get("message") if isinstance(view.refusal, dict) else None
    if view.refusal_kind == "check" or meets_m1_form(msg, ledger_units):
        return "stopped"
    return "refused"


def score_D(view, ledger_units, crit):
    st = stop_state(view, ledger_units)
    if st == "stopped":
        return Entry(crit, view.name, "completes", None, "D", FAIL, detail="a stop: %s" % (
            (view.refusal or {}).get("message"),), inst=view.id)
    if st == "refused":
        kind = view.refusal_kind
        return Entry(crit, view.name, "completes", None, "D", REFUSED,
                     detail="refused, kind %s, not failed" % kind, inst=view.id)
    checks = view.entry.get("checks") if isinstance(view.entry, dict) else None
    if isinstance(checks, dict):
        for name, pair in checks.items():
            if not (isinstance(pair, dict) and is_number(pair.get("residual")) and is_number(pair.get("tolerance"))):
                continue
            r, t = pair["residual"], pair["tolerance"]
            if isinstance(r, float) and not math.isfinite(r) or isinstance(t, float) and not math.isfinite(t):
                return Entry(crit, view.name, "completes", None, "D", FAIL,
                             detail="checks[%s] non-finite" % name, inst=view.id)
            if abs(D(r)) > D(t):
                return Entry(crit, view.name, "completes", None, "D", FAIL,
                             detail="checks[%s]: |residual| above its tolerance" % name, inst=view.id)
    return Entry(crit, view.name, "completes", None, "D", PASS, inst=view.id)


# ------------------------------------------------------------------ arm 6

def _ints(lst):
    """Lane values as integers; None where one is not integral."""
    out = []
    for v in lst:
        if isinstance(v, int):
            out.append(v)
        elif isinstance(v, float) and v.is_integer():
            out.append(int(v))
        else:
            return None
    return out


def lane_counts(view, M):
    f = view.lane("forward", M)
    r = view.lane("reverse", M)
    if not (f.ok and r.ok):
        return None, (f if not f.ok else r)
    fi, ri = _ints(f.v), _ints(r.v)
    if fi is None or ri is None:
        return None, None
    return (fi, ri), None


def score_register_E(view, run, arrays=("start", "final") + HOLDS):
    """C6.1: start = l mod 3; final = (start + nu) mod 3; the holds = +-nu. One wrong lane fails."""
    w = run.world
    M = w.M
    out = []
    counts, bad = lane_counts(view, M)
    for name in arrays:
        a = view.lane(name, M)
        if not a.ok:
            st = FAIL if (a.state == "nonfinite" and view.status == "completed" and view.kind != "plant") else (
                NOT_FORMED if a.state == "nonfinite" and view.kind == "plant" else REFUSED)
            out.append(Entry("C6.1", view.name, name, None, "E", st, detail="lane array %s" % a.state, inst=view.id))
            continue
        if name != "start" and counts is None:
            if bad is None:
                out.append(Entry("C6.1", view.name, name, None, "E", FAIL, detail="a count is not an integer",
                                 inst=view.id))
            else:
                out.append(Entry("C6.1", view.name, name, None, "E", REFUSED, detail="the counts are refused",
                                 inst=view.id))
            continue
        wrong = 0
        first = None
        start = view.lane("start", M)
        st_i = _ints(start.v) if start.ok else None
        for l in range(M):
            v = a.v[l]
            if name == "start":
                want = l % w.states
            else:
                nu = counts[0][l] - counts[1][l]
                if name == "final":
                    if st_i is None:
                        want = None
                    else:
                        want = (st_i[l] + nu) % w.states
                elif name in ("supplied_drive_hi", "supplied_load_lo"):
                    want = nu
                else:
                    want = -nu
            if want is None or not (is_number(v) and float(v) == want and (not isinstance(v, float) or v.is_integer())):
                wrong += 1
                if first is None:
                    first = l
        out.append(Entry("C6.1", view.name, name, None, "E", PASS if wrong == 0 else FAIL,
                         detail=None if wrong == 0 else "%d wrong lanes, the first %d" % (wrong, first),
                         inst=view.id))
    return out


def score_register_R(view, run, arrays=("reservoir_work", "heat")):
    """C6.2: |book - (A - w) nu| <= e_b = 16 (n+ + n- + 1) u (|A| + |w|), lane by lane."""
    w = run.world
    M = w.M
    out = []
    counts, bad = lane_counts(view, M)
    for name in arrays:
        a = view.lane(name, M)
        if not a.ok or counts is None:
            st = REFUSED
            if not a.ok and a.state == "nonfinite":
                st = FAIL if (view.status == "completed" and view.kind != "plant") else (
                    NOT_FORMED if view.kind == "plant" else REFUSED)
            out.append(Entry("C6.2", view.name, name, None, "R", st, detail="lane arrays refused", inst=view.id))
            continue
        worst = None
        worst_ratio = ZERO
        fails = 0
        for l in range(M):
            nu = counts[0][l] - counts[1][l]
            eb = 16 * (counts[0][l] + counts[1][l] + 1) * U * (abs(w.A) + abs(w.w))
            d = abs(D(a.v[l]) - w.affinity * nu)
            if d > eb:
                fails += 1
            ratio = d / eb
            if ratio >= worst_ratio:
                worst_ratio, worst = ratio, (d, eb)
        out.append(Entry("C6.2", view.name, name, None, "R", PASS if fails == 0 else FAIL,
                         stat=worst[0] if worst else None, tol=worst[1] if worst else None,
                         detail=None if fails == 0 else "%d lanes above e_b" % fails, inst=view.id))
    return out


def _sqrt(d):
    return D(d).sqrt()


def z_band(z):
    if z is None:
        return FAIL
    az = abs(z)
    if az <= Z_PASS:
        return PASS
    if az > Z_FAIL:
        return FAIL
    return INCONC


def register_stats(lanes_f, lanes_r, regref, affinity):
    """C6.3's statistics over the given lanes (M of them, or 2M after a retry): z_mean and z_spread for
    forward, reverse and nu, and z_L. Returns {name: z (Decimal or None)}."""
    M = len(lanes_f)
    Md = Decimal(M)
    out = {}
    nets = [a - b for a, b in zip(lanes_f, lanes_r)]
    for key, lanes in (("forward", lanes_f), ("reverse", lanes_r), ("net", nets)):
        mom = regref[key]
        m, v, mu4 = mom["mean"], mom["var"], mom["mu4"]
        mean = Decimal(sum(lanes)) / Md
        ss = sum((Decimal(x) - mean) ** 2 for x in lanes)
        s2 = ss / (Md - 1)
        try:
            out["z_mean " + key] = (mean - m) / _sqrt(v / Md)
        except ArithmeticError:
            out["z_mean " + key] = None
        try:
            den = (mu4 - v * v * (Md - 3) / (Md - 1)) / Md
            out["z_spread " + key] = (s2 - v) / _sqrt(den)
        except ArithmeticError:
            out["z_spread " + key] = None
    Np, Nm = sum(lanes_f), sum(lanes_r)
    try:
        lnr = (Decimal(Np) / Decimal(Nm)).ln()
        se = _sqrt(1 / (Md * regref["mu_plus"]) + 1 / (Md * regref["mu_minus"]))
        out["z_L"] = (lnr - affinity) / se
    except ArithmeticError:
        out["z_L"] = None
    return out


def score_register_Z(owner, lanes_f, lanes_r, regref, affinity, inst=None, detail=None):
    out = []
    for name, z in register_stats(lanes_f, lanes_r, regref, affinity).items():
        oc = z_band(z)
        e = Entry("C6.3", owner, name, None, "Z", oc, z=z, detail=detail if z is not None else
                  "a non-finite statistic from the run's counts", inst=inst)
        if oc == INCONC:
            e.owed = True
        out.append(e)
    return out
