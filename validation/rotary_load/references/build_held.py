"""Arms 3 and 5: the worlds' series, their cases, SPEC.md 8's checks 1, 2, 3, 5, 7, 9, 10, and the plants placed
on held-drive and free-rotor worlds (P1 to P6, P8 to P10, P17)."""
from decimal import Decimal as D
from fractions import Fraction

from rl_core import (U, N_F, s40, acc3, dec_frac, segment_index_at, solve_root, f_of, overlap, frac, pi)
from rl_held import HeldWorld, ACCUMULATED, E9
import rl_b64

ONE = D(1)


def chk(name, residual, bound):
    """A check that passes where |residual| <= bound (reading 1, item 1: every check but 11 and 12)."""
    return {"name": name, "residual": s40(residual), "bound": s40(bound), "passes": bool(abs(residual) <= bound)}


def chk_ge(name, statistic, bound):
    """Checks 11 and 12 (reading 1, item 1): they pass where the statistic is at least its bound."""
    return {"name": name, "residual": s40(statistic), "bound": s40(bound), "passes": bool(statistic >= bound)}


def count_str(c):
    """An exact count as an integer string; an expected count (an expectation) as a 40-digit decimal."""
    c = D(c)
    return str(int(c)) if c == c.to_integral_value() else s40(c)


def plant_row(plant, check, series, klass, world, step_s, time_s, honest, planted, distance, tol,
              expected_count=None, planted_order=None):
    if klass == "E":
        if distance == 0:
            raise ValueError("an E plant row with a zero distance: %s %s" % (plant, series))
        margin, no_margin, tol_s = None, True, "0"
    elif klass == "Z":
        margin, no_margin, tol_s = s40(distance / tol), False, "6"      # SPEC.md 6: 6 in expected_tolerance
        assert tol == 6
    else:
        margin, no_margin, tol_s = s40(distance / tol), False, s40(tol)
    return {"plant": plant, "check": check, "series": series, "class": klass, "world": world, "step_s": step_s,
            "time_s": time_s, "honest": None if honest is None else s40(honest),
            "planted": None if planted is None else s40(planted), "distance": s40(distance),
            "expected_tolerance": tol_s, "margin": margin, "no_margin": no_margin,
            "expected_count": None if expected_count is None else count_str(expected_count),
            "planted_order": None if planted_order is None else s40(planted_order),
            "_margin": None if klass == "E" else distance / tol, "_order": planted_order}


def run_steps(runs, world, roles=("judged",)):
    out = []
    for r in runs:
        if r["world"] == world and r["role"] in roles and r["step"] is not None:
            h = Fraction(r["step"]["s"])
            if h not in out:
                out.append(h)
    return sorted(out, reverse=True)


def divides(h, t):
    return (Fraction(t) / h).denominator == 1


# ------------------------------------------------------------------------------------- world document

def world_doc(w):
    series = {}
    for y in w.series_names():
        cl, va, ac, sc = [], [], [], []
        for t in w.outputs:
            k = w.klass(y, t)
            v = w.value(y, t)
            if k == "E":
                if v != 0:
                    raise ValueError("an E entry that is not zero: %s %s %s" % (w.name, y, t))
                cl.append("E"); va.append("0"); ac.append("0"); sc.append("0")
            else:
                s = w.scale(y, t)
                if s == 0:
                    raise ValueError("a non-E entry of zero scale: %s %s %s" % (w.name, y, t))
                if v == 0:
                    raise ValueError("an exact zero outside class E (reading 1, item 2): %s %s %s" % (w.name, y, t))
                cl.append(k); va.append(s40(v)); ac.append(acc3(w.accuracy(y, t))); sc.append(s40(s))
        series[y] = {"class": cl, "value": va, "accuracy": ac, "scale": sc}
    return {"times_s": list(w.outputs_f), "series": series}


def cases_doc(w):
    segs = []
    sched_times = [t for t, _ in w.block["torque_pN_nm"]]
    for k, c in enumerate(w.cases):
        from_s = sched_times[k] if k < len(sched_times) else None
        to_s = sched_times[k + 1] if k + 1 < len(sched_times) else w.block["end_s"]
        re = w.rate_error(k)
        red = {y: {"alpha": s40(a), "beta_plus": s40(bp), "beta_minus": s40(bm)} for y, (a, bp, bm) in re.items()}
        if w.turned:
            seg = {"from_s": from_s, "to_s": to_s, "j_star": s40(c["j"]), "j_free": s40(c["jfree"]),
                   "j_plus": s40(c["jp"]), "j_minus": s40(c["jm"]), "f_prime": s40(c["fprime"]),
                   "e_bar": s40(c["ebar"]), "omega": s40(c["omega"]), "w": s40(c["w"]), "X": s40(c["X"]),
                   "rate_error": red}
        else:
            seg = {"from_s": from_s, "to_s": to_s, "j_star": None, "j_free": None, "j_plus": None,
                   "j_minus": None, "f_prime": None, "e_bar": None, "omega": s40(c["omega"]), "w": None,
                   "X": None, "rate_error": red}
        segs.append(seg)
    if len(w.cases) != len(sched_times):
        raise ValueError("segments and the torque schedule differ in %s" % w.name)
    return {"segments": segs, "max": None, "max_state": None, "start": None}


# --------------------------------------------------------------------------------------------- checks

def check1(w):
    worst = D(0)
    for c in w.cases:
        r = c["root"]
        j = c["j"]
        if c["closed"] is not None:
            cf = c["closed"]
            den = abs(j) if j != 0 else ONE
            worst = max(worst, (abs(cf - j) / den) / D('1e-45'))
        fres = abs(f_of(w.bp, w.bm, c["w0"], w.r, w.lam, j))
        worst = max(worst, (fres / (abs(j) + c["jp"] + c["jm"])) / D('1e-50'))
        lo, hi = (D(0), c["jfree"]) if c["jfree"] >= 0 else (c["jfree"], D(0))
        if not (lo <= j <= hi):
            worst = max(worst, D(2))
    return chk("1 " + w.name, worst, ONE)


def check2(w):
    worst = D(0)
    for c in w.cases:
        e = (-c["X"]).exp()
        worst = max(worst, abs(c["jp"] / c["jm"] - e) / e)
    return chk("2 " + w.name, worst, D('1e-45'))


def check3(w):
    worst = D(0)
    for t in w.outputs:
        if t == 0:
            continue
        Wp, Wx, Dh, Qk = (w.value(y, t) for y in ("population_work", "external_work", "drag_heat", "kinetic_heat"))
        sWp, sWx, sD, sQ = (w.scale(y, t) for y in ("population_work", "external_work", "drag_heat", "kinetic_heat"))
        dr = w.drawn(t)
        sdr = w.drawn_scale(t)
        worst = max(worst, abs(Wp + Wx - Dh) / (sWp + sWx + sD))
        worst = max(worst, abs(dr + Wx - Qk - Dh) / (sdr + sWx + sQ + sD))
    return chk("3 " + w.name, worst, D('1e-40'))


def check3_strings(w):
    """Reported only: the identities on the published 40-digit strings, against the strings' accuracies."""
    worst = D(0)
    for t in w.outputs:
        if t == 0:
            continue
        vals = {}
        accs = {}
        for y in ("population_work", "external_work", "drag_heat", "kinetic_heat"):
            if w.klass(y, t) == "E":
                vals[y], accs[y] = D(0), D(0)
            else:
                vals[y] = D(s40(w.value(y, t)))
                accs[y] = D(acc3(w.accuracy(y, t)))
        r1 = abs(vals["population_work"] + vals["external_work"] - vals["drag_heat"])
        a1 = accs["population_work"] + accs["external_work"] + accs["drag_heat"]
        if a1 > 0:
            worst = max(worst, r1 / a1)
    return worst


def check5(w):
    """T5f, T5r: theta and D against LAWS.md 7's sums, formed apart; the mean-speed shortcut at most D."""
    worst = D(0)
    g = w.gamma
    for t in w.outputs:
        if t == 0:
            continue
        s_tau = D(0)
        s_tau2 = D(0)
        for c in w.cases:
            dt = overlap(c["t0"], c["t1"], t)
            if dt:
                s_tau += c["tau"] * dec_frac(dt)
                s_tau2 += c["tau"] * c["tau"] * dec_frac(dt)
        th_sum = s_tau / g
        D_sum = w.Nr * s_tau2 / g * E9
        th = w.value("theta", t)
        Dh = w.value("drag_heat", t)
        worst = max(worst, abs(th - th_sum) / w.scale("theta", t) / D('1e-40'))
        if w.scale("drag_heat", t) > 0:
            worst = max(worst, abs(Dh - D_sum) / w.scale("drag_heat", t) / D('1e-40'))
        shortcut = w.Nr * g * th * th / dec_frac(t) * E9
        if shortcut > Dh:
            worst = max(worst, D(2))
    return chk("5 " + w.name, worst, ONE)


def check7(w):
    return chk("7 " + w.name, abs(w.cases[0]["X"]), D('1e-14'))


def check9(w):
    worst = max(w.r * c["ebar"] for c in w.cases)
    return chk("9 " + w.name, worst, D(2) ** -20)


def check10(w, steps):
    """The binary64 emulation's largest fraction of the R bounds at the ceilings, over the world's steps."""
    worst = D(0)
    per_step = {}
    for h in steps:
        outs = [t for t in w.outputs if divides(h, t)]
        rows = rl_b64.held_rows(w.block, h, outs)
        ws = D(0)
        for y in w.series_names():
            for t in outs:
                if w.klass(y, t) != "R":
                    continue
                ref = w.value(y, t)
                tol = w.tolerance(y, t, h, w.accuracy(y, t))
                fr = abs(D(rows[t][y]) - ref) / tol
                ws = max(ws, fr)
        per_step[h] = ws
        worst = max(worst, ws)
    return chk("10 " + w.name, worst, ONE), per_step


# --------------------------------------------------------------------------------------------- plants

def best_R(w, series, h, planted_fn, plant, check, world, step_s, include_t0_omega=True):
    """The best entry of a named R check: the largest distance over the honest tolerance at the ceilings."""
    best = None
    for t in w.outputs:
        if not divides(h, t):
            continue
        if w.klass(series, t) != "R":
            continue
        hv = w.value(series, t)
        pv = planted_fn(series, t)
        dist = abs(pv - hv)
        tol = w.tolerance(series, t, h, w.accuracy(series, t))
        ratio = dist / tol
        if best is None or ratio > best[0]:
            best = (ratio, t, hv, pv, dist, tol)
    ratio, t, hv, pv, dist, tol = best
    return plant_row(plant, check, series, "R", world, step_s, float(t), hv, pv, dist, tol)


class PlantedHeld:
    """A planted world of arm 3 or 5, at constant rates per segment, with the honest world's segments."""

    def __init__(self, w, seg_rates):
        self.w = w
        self.seg_rates = seg_rates          # list per segment: {series: rate}, plus 'omega'

    def value(self, y, t):
        t = Fraction(t)
        if y == "omega":
            return self.seg_rates[segment_index_at(self.w.segs, t)]["omega"]
        tot = D(0)
        for c, sr in zip(self.w.cases, self.seg_rates):
            dt = overlap(c["t0"], c["t1"], t)
            if dt:
                tot += sr[y] * dec_frac(dt)
        return tot


def planted_rates_turned(w, k, j, jp, jm, w_load, X, gamma=None):
    g = w.gamma if gamma is None else gamma
    c = w.cases[k]
    Th, Nr = w.Theta, w.Nr
    om = Th * j
    return {"omega": om, "theta": om, "drag_heat": Nr * g * om * om * E9,
            "external_work": Nr * c["tau"] * om * E9,
            "population_work": Nr * w.kBT * j * w_load * E9,
            "kinetic_heat": -Nr * w.kBT * j * X * E9,
            "forward": Nr / N_F * jp, "reverse": Nr / N_F * jm}


def series_block(fn, names, times):
    return {y: {"times_s": [float(t) for t in times], "value": [s40(fn(y, t)) for t in times]} for y in names}


def step_times(w, h):
    """Every step time n h of a run, n = 0 to N (reading 1, item 6: every step time is present)."""
    n = (w.end / h)
    assert n.denominator == 1
    return [h * i for i in range(0, n.numerator + 1)]


def plant_P1(w, h, step_s, name_run):
    rows = [best_R(w, "population_work", h, lambda y, t: D(0), "P1", "C3.1", w.name, step_s)]
    ts = step_times(w, h)
    rep = {"plant": "P1", "run": name_run, "ledger": "rotor_energy", "times_s": [float(t) for t in ts],
           "residual": [s40(-w.value("drag_heat", t)) for t in ts],
           "scale": [s40(w.scale("drag_heat", t)) for t in ts],      # W_p booked 0, W_x = 0
           "truncation": ["0" for _ in ts]}
    return rows, [rep], {}


def plant_P2(w, h, step_s, name_run):
    assert w.gamma == 0
    srs = []
    for k, c in enumerate(w.cases):
        w0, lam = c["w0"], w.lam
        jpp = w.bp * (lam * w0).exp()
        jmp = w.bm * (-(1 - lam) * w0).exp()
        jpl = jpp - jmp
        wl = w0
        sr = planted_rates_turned(w, k, jpl, jpp, jmp, wl, w.x - wl)       # Q_k at X = x - w
        sr["drawn"] = -w.RT * (w.Nr / N_F * jpl) * w.x
        srs.append(sr)
    P = PlantedHeld(w, srs)
    rows = [best_R(w, y, h, P.value, "P2", "C3.1", w.name, step_s)
            for y in ("omega", "theta", "forward", "reverse", "external_work", "population_work", "kinetic_heat")]
    ts = step_times(w, h)
    res, sc = [], []
    for t in ts:
        res.append(s40(2 * P.value("external_work", t)))
        tot = D(0)
        for c, sr in zip(w.cases, srs):
            dt = overlap(c["t0"], c["t1"], t)
            if dt:
                tot += (abs(sr["drawn"]) + abs(sr["external_work"]) + abs(sr["kinetic_heat"]) +
                        abs(sr["drag_heat"])) * dec_frac(dt)
        sc.append(s40(tot))
    rep = {"plant": "P2", "run": name_run, "ledger": "energy", "times_s": [float(t) for t in ts],
           "residual": res, "scale": sc, "truncation": ["0" for _ in ts]}
    ps = {"%s|%r" % (w.name, float(h)): series_block(P.value, w.series_names(),
                                                     [t for t in w.outputs if divides(h, t)])}
    return rows, [rep], ps


def plant_P3(w, h, step_s, name_run):
    kappa20 = w.kappa / 20
    Js = kappa20 * w.cP * (1 - w.x.exp())
    js = Js * N_F / w.Nr
    Th = w.Theta

    def pv(y, t):
        assert y == "theta"
        return w.value("theta", t) + Th * js * dec_frac(Fraction(t))
    rows = [best_R(w, "theta", h, pv, "P3", "C3.1", w.name, step_s)]
    ts = step_times(w, h)
    res = [s40(Th * js * dec_frac(t)) for t in ts]
    sc = []
    for t in ts:
        tot = D(0)
        for c in w.cases:
            dt = overlap(c["t0"], c["t1"], t)
            if dt:
                tot += (abs(Th * (c["j"] + js)) + Th * abs(c["j"])) * dec_frac(dt)
        sc.append(s40(tot))
    rep = {"plant": "P3", "run": name_run, "ledger": "rotor_turns", "times_s": [float(t) for t in ts],
           "residual": res, "scale": sc, "truncation": ["0" for _ in ts]}
    return rows, [rep], {}


def planted_P4(w):
    srs = []
    for k, c in enumerate(w.cases):
        root = solve_root(w.bp - w.bm, D(0), c["w0"], w.r, w.lam)
        jpl = root.j
        wl = c["w0"] + w.r * jpl
        jpp = w.bp * (-w.lam * wl).exp()
        jmp = jpp * w.x.exp()
        srs.append(planted_rates_turned(w, k, jpl, jpp, jmp, wl, w.x + wl))
    return PlantedHeld(w, srs)


def plant_P4(w, h, step_s, name_run, check):
    P = planted_P4(w)
    names = ["omega", "theta", "drag_heat", "population_work", "kinetic_heat", "forward", "reverse"]
    if any(c["tau"] != 0 for c in w.cases):
        names.append("external_work")
    rows = [best_R(w, y, h, P.value, "P4", check, w.name, step_s) for y in names]
    ps = {"%s|%r" % (w.name, float(h)): series_block(P.value, w.series_names(),
                                                     [t for t in w.outputs if divides(h, t)])}
    return rows, [], ps


def plant_P5(w, h, step_s, name_run):
    g = w.gamma

    def shortcut(t):
        t = Fraction(t)
        if t == 0:
            return D(0)
        th = w.value("theta", t)
        return w.Nr * g * th * th / dec_frac(t) * E9
    rows = [best_R(w, "drag_heat", h, lambda y, t: shortcut(t), "P5", "C5.1", w.name, step_s)]
    ts = step_times(w, h)
    res, sc = [], []
    tv = D(0)
    prev = D(0)
    for t in ts:
        s = shortcut(t)
        tv += abs(s - prev)
        prev = s
        res.append(s40(w.value("drag_heat", t) - s))
        sc.append(s40(w.scale("external_work", t) + tv))
    rep = {"plant": "P5", "run": name_run, "ledger": "rotor_energy", "times_s": [float(t) for t in ts],
           "residual": res, "scale": sc, "truncation": ["0" for _ in ts]}
    return rows, [rep], {}


def plant_P6(w, h, step_s, name_run, check):
    assert w.block["rotor"]["drag"]["per"] == "Hz"
    from rl_core import dbl
    gp = dbl(w.block["rotor"]["drag"]["value"])
    wp = HeldWorld(w.name, w.block, overrides={"gamma": gp})

    def pv(y, t):
        return wp.value(y, t)
    if w.turned:
        names = ["omega", "theta", "drag_heat", "population_work", "kinetic_heat", "forward", "reverse"]
    else:
        names = ["omega", "theta", "drag_heat", "external_work"]
    rows = [best_R(w, y, h, pv, "P6", check, w.name, step_s) for y in names]
    ps = {"%s|%r" % (w.name, float(h)): series_block(pv, w.series_names(),
                                                     [t for t in w.outputs if divides(h, t)])}
    return rows, [], ps


def plant_P8(w, h, step_s, name_run):
    f = w.Nr / N_F
    rows = [best_R(w, "theta", h, lambda y, t: w.value("theta", t) * f, "P8", "C3.1", w.name, step_s)]
    ts = step_times(w, h)
    rep = {"plant": "P8", "run": name_run, "ledger": "rotor_turns", "times_s": [float(t) for t in ts],
           "residual": [s40(w.value("theta", t) * (f - 1)) for t in ts],
           "scale": [s40(w.scale("theta", t) * f + w.scale("theta", t)) for t in ts],
           "truncation": ["0" for _ in ts]}
    return rows, [rep], {}


def plant_P9(w, h, step_s, name_run):
    assert len(w.cases) == 1
    c = w.cases[0]
    hd = dec_frac(h)
    Th, r, lam, w0 = w.Theta, w.r, w.lam, c["w0"]
    ts = step_times(w, h)
    js = [D(0)]
    # t = 0: no step has run; the law's j_0 = 0 gives omega_p(0) = Theta j_0 = 0
    theta_p, omega_p, R9, sR = {ts[0]: D(0)}, {ts[0]: D(0)}, ["0"], ["0"]
    sum_j = D(0)
    sum_r = D(0)
    sum_wp = D(0)
    sum_d = D(0)
    for i, t in enumerate(ts[1:], start=1):
        u = w0 + r * js[-1]
        jp = w.bp * (-lam * u).exp()
        jm = w.bm * ((1 - lam) * u).exp()
        jn = jp - jm
        sum_j += jn
        sum_r += jn * (js[-1] - jn)
        sum_wp += jn * u
        sum_d += jn * jn
        js.append(jn)
        theta_p[t] = Th * hd * sum_j
        omega_p[t] = Th * jn
        R9.append(s40(w.Nr * w.gamma * Th * Th * hd * sum_r * E9))
        Wpp = w.Nr * w.kBT * hd * sum_wp * E9
        Dp = w.Nr * w.gamma * Th * Th * hd * sum_d * E9
        sR.append(s40(abs(Wpp) + abs(Dp)))

    def pv(y, t):
        t = Fraction(t)
        return D(0) if t == 0 else theta_p[t]
    rows = [best_R(w, "theta", h, pv, "P9", "C3.1", w.name, step_s)]
    rep = {"plant": "P9", "run": name_run, "ledger": "rotor_energy", "times_s": [float(t) for t in ts],
           "residual": R9, "scale": sR, "truncation": ["0" for _ in ts]}
    ps = {"%s|%r" % (w.name, float(h)): {
        "theta": {"times_s": [float(t) for t in ts], "value": [s40(theta_p[t]) for t in ts]},
        "omega": {"times_s": [float(t) for t in ts], "value": [s40(omega_p[t]) for t in ts]}}}
    return rows, [rep], ps


def plant_P10(w, h, step_s):
    rows = []
    outs = [t for t in w.outputs if divides(h, t)]
    for y in ("theta", "drag_heat"):
        # C3.2 at t = 0 reads y(t_1) in place of y(0); every other E entry of y is compared too
        count = 0
        best = None
        for i, t in enumerate(outs[:-1]):
            if w.klass(y, t) != "E":
                continue
            hv = w.value(y, t)
            pv = w.value(y, outs[i + 1])
            d = abs(pv - hv)
            if d != 0:
                count += 1
                if best is None or d > best[0]:
                    best = (d, t, hv, pv)
        d, t, hv, pv = best
        rows.append(plant_row("P10", "C3.2", y, "E", w.name, step_s, float(t), hv, pv, d, None,
                              expected_count=count))
    return rows


def plant_P17(w, h, step_s):
    hd = dec_frac(h)
    taus = [c["tau"] for c in w.cases]
    tau_high = max(abs(t) for t in taus)
    off = hd * tau_high / w.gamma
    count = 0
    first = None
    outs = [t for t in w.outputs if divides(h, t)]
    for k, c in enumerate(w.cases):
        if c["tau"] != 0:
            continue
        last = (k == len(w.cases) - 1)
        inside = [t for t in outs if c["t0"] <= t and (t < c["t1"] or (last and t <= c["t1"]))]
        if len(inside) >= 2:
            count += len(inside) - 1
            if first is None:
                first = inside[1]
    hv = w.value("theta", first)
    return [plant_row("P17", "C5.2", "theta", "E", w.name, step_s, float(first), hv, hv + off, off, None,
                      expected_count=count)]
