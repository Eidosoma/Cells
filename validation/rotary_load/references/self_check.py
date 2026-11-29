"""The references' self-check: CRITERIA.md 4's C0, as this author reads it, on the files in <out>, plus an
independent recomputation of arms 3, 5 and 6 (a plain bisection, not the writer's Newton) and arm 4's identities on
the published strings. It imports none of the writer's modules: every formula is written again here.

  python self_check.py --out <dir>
"""
import argparse
import hashlib
import json
import math
import os
import sys
from decimal import Decimal as D, getcontext, localcontext
from fractions import Fraction

getcontext().prec = 60
HERE = os.path.dirname(os.path.abspath(__file__))
SPEC_INPUTS = os.path.join(HERE, "..", "spec", "inputs.json")
TOP = ["kind", "arm", "inputs_sha256", "constants", "worlds", "cases", "register", "plants", "plants_reported",
       "planted_series", "checks", "reported", "provenance"]
LIT = {"N_A": "6.02214076e23", "k_B": "1.380649e-23", "e": "1.602176634e-19", "n_f": "602214076"}
NA, KB, QE, NF = D(LIT["N_A"]), D(LIT["k_B"]), D(LIT["e"]), D(LIT["n_f"])
U = D(2) ** -53
ACC = {"theta", "drag_heat", "external_work", "population_work", "kinetic_heat", "forward", "reverse"}
PROBLEMS = []


def bad(msg):
    PROBLEMS.append(msg)


def s40_(x):
    if x == 0:
        return "0"
    from decimal import Context, ROUND_HALF_EVEN
    return format(Context(prec=40, rounding=ROUND_HALF_EVEN).plus(x), '.39e')


def no_dupes(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        bad("duplicate key in %s" % keys)
    return dict(pairs)


def PI():
    with localcontext() as c:
        c.prec = 80
        # Machin
        def at(x):
            x = D(x); x2 = x * x; t = 1 / x; s = t; k = 1; sg = -1
            while True:
                t /= x2
                d = t / (2 * k + 1)
                if d < D(10) ** -75:
                    return s
                s += sg * d; sg = -sg; k += 1
        return 4 * (4 * at(5) - at(239))


PI_ = PI()


def d(x):
    return D(x)


def segs_of(block):
    times = sorted({Fraction(t) for t, _ in block["torque_pN_nm"]} | {Fraction(t) for t, _ in block["lock"]})
    end = Fraction(block["end_s"])
    out = []
    for i, t0 in enumerate(times):
        t1 = times[i + 1] if i + 1 < len(times) else end
        tau = [v for t, v in block["torque_pN_nm"] if Fraction(t) <= t0][-1]
        lk = [v for t, v in block["lock"] if Fraction(t) <= t0][-1]
        out.append((t0, t1, tau, lk))
    return out


def seg_at(segs, t):
    for k, (t0, t1, _, _) in enumerate(segs):
        if t0 <= t and (t < t1 or (k == len(segs) - 1 and t <= t1)):
            return k
    raise ValueError(t)


def gamma_of(rot):
    v = d(rot["drag"]["value"])
    return v if rot["drag"]["per"] == "rad_per_s" else v / (2 * PI_)


# ----------------------------------------------------------------------------- SPEC.md 4's classes, again

def expected_class(arm, block, y, t):
    t = Fraction(t)
    segs = segs_of(block)
    gamma = gamma_of(block["rotor"])
    if t == 0 and y in ACC:
        return "E"
    nz = [Fraction(tt) for tt, v in block["torque_pN_nm"] if v != 0]
    if y == "external_work":
        if not nz or t <= nz[0]:
            return "E"
    # reading 1, item 2: a free rotor has not moved inside a leading zero-torque segment
    if not block["rotor"]["turned"] and y in ("theta", "drag_heat") and (not nz or t <= nz[0]):
        return "E"
    if y == "drag_heat" and gamma == 0:
        return "E"
    if y == "omega":
        k = seg_at(segs, t)
        _, _, tau, lk = segs[k]
        if lk == 1 or (not block["rotor"]["turned"] and tau == 0):
            return "E"
    if arm == 4:
        if t == 0:
            return "R"
        return "S"
    return "R"


# ----------------------------------------------------------------------------- a plain bisection root

def bisect_root(bp, bm, w0, r, lam, digits=55):
    jf = bp * (-lam * w0).exp() - bm * ((1 - lam) * w0).exp()
    if r == 0 or jf == 0:
        return jf
    lo, hi = (D(0), jf) if jf > 0 else (jf, D(0))
    width = abs(jf) * D(10) ** -digits
    while hi - lo > width:
        mid = (lo + hi) / 2
        u = w0 + r * mid
        f = mid - bp * (-lam * u).exp() + bm * ((1 - lam) * u).exp()
        if f > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def held_params(block):
    T = d(block["temperature_K"])
    kBT = KB * T * D(10) ** 21
    rot = block["rotor"]
    p = {"kBT": kBT, "RT": kBT * D("1e-9") * NF, "Nr": d(rot["count"]), "gamma": gamma_of(rot),
         "turned": rot["turned"]}
    if rot["turned"]:
        ion, pop = block["ion"], block["population"]
        cP, cN = d(ion["start_mM"]["P"]), d(ion["start_mM"]["N"])
        p.update({"x": (cN / cP).ln(), "lam": d(pop["load_share"]), "Theta": 2 * PI_ / d(pop["steps_per_turn"]),
                  "kappa": d(pop["capacity_fmol_s"])})
        p["bp"] = p["kappa"] * cP * NF / p["Nr"]
        p["bm"] = p["kappa"] * cN * NF / p["Nr"]
        p["r"] = p["Theta"] ** 2 * p["gamma"] / kBT
    return p


def held_rates(p, tau):
    tau = d(tau)
    Nr, g = p["Nr"], p["gamma"]
    if not p["turned"]:
        om = tau / g
        return {"theta": om, "omega": om, "drag_heat": Nr * g * om * om * D("1e-9"),
                "external_work": Nr * tau * om * D("1e-9")}, None
    w0 = -p["Theta"] * tau / p["kBT"]
    j = bisect_root(p["bp"], p["bm"], w0, p["r"], p["lam"])
    w = w0 + p["r"] * j
    jp = p["bp"] * (-p["lam"] * w).exp()
    jm = p["bm"] * ((1 - p["lam"]) * w).exp()
    om = p["Theta"] * j
    X = p["x"] + w
    rates = {"theta": om, "omega": om, "drag_heat": Nr * g * om * om * D("1e-9"),
             "external_work": Nr * tau * om * D("1e-9"),
             "population_work": Nr * p["kBT"] * j * w * D("1e-9"),
             "kinetic_heat": -Nr * p["kBT"] * j * X * D("1e-9"),
             "forward": Nr / NF * jp, "reverse": Nr / NF * jm}
    return rates, {"j": j, "w0": w0, "w": w, "jp": jp, "jm": jm, "X": X}


# ----------------------------------------------------------------------------- the file checks

def check_file(path, inputs, inputs_sha, arm, registered):
    raw = open(path, "rb").read()
    doc = json.loads(raw, object_pairs_hook=no_dupes)
    name = os.path.basename(path)
    for k in TOP:
        if k not in doc:
            bad("%s: missing key %s" % (name, k))
    if doc["inputs_sha256"] != inputs_sha:
        bad("%s: inputs_sha256" % name)
    if doc["constants"] != LIT:
        bad("%s: constants" % name)
    if doc["arm"] != arm:
        bad("%s: arm" % name)
    if raw != (json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode():
        bad("%s: bytes are not the canonical form" % name)
    worlds = inputs["worlds"]
    warm = {}
    for r in inputs["runs"]:
        warm.setdefault(r["world"], r["arm"])
    n_entries = 0
    # ---- worlds: classes, zeros, scales, accuracies
    for wn, wd in doc["worlds"].items():
        block = worlds[wn]
        a = warm[wn]
        if wd["times_s"] != block["outputs_s"]:
            bad("%s %s: times" % (name, wn))
        for y, s in wd["series"].items():
            for i, t in enumerate(wd["times_s"]):
                n_entries += 1
                cl = s["class"][i]
                ex = expected_class(a, block, y, t)
                if cl != ex:
                    bad("%s %s %s t=%s: class %s, SPEC.md 4 gives %s" % (name, wn, y, t, cl, ex))
                if cl == "E":
                    if (s["value"][i], s["accuracy"][i], s["scale"][i]) != ("0", "0", "0"):
                        bad("%s %s %s t=%s: an E entry not 0" % (name, wn, y, t))
                    continue
                if D(s["value"][i]) == 0:
                    bad("%s %s %s t=%s: an exact zero outside class E (reading 1, item 2)" % (name, wn, y, t))
                sc = D(s["scale"][i])
                acc = D(s["accuracy"][i])
                if sc <= 0:
                    bad("%s %s %s t=%s: a non-E entry of zero scale" % (name, wn, y, t))
                lim = (D("1e-30") if a == 4 else D("1e-38")) * sc
                if acc > lim:
                    bad("%s %s %s t=%s: accuracy %s above its bound" % (name, wn, y, t, acc))
        if a in (3, 5):
            check_held_world(name, wn, block, wd, doc["cases"][wn])
        if a == 4:
            check_pool_world(name, wn, block, wd, doc["cases"][wn])
    for gn, gd in doc["register"].items():
        check_register(name, gn, worlds[gn], gd)
    # ---- checks: presence by name, passes against residual and bound
    want = set()
    for wn in doc["worlds"]:
        a = warm[wn]
        tr = worlds[wn]["rotor"]["turned"]
        if a == 3:
            want |= {"%d %s" % (n, wn) for n in (1, 2, 3, 9, 10)}
        if a == 4:
            want |= {"%d %s" % (n, wn) for n in (4, 9, 10, 12)}
        if a == 5:
            want |= {"%d %s" % (n, wn) for n in ((1, 2, 3, 9, 10) if tr else (5, 10))}
    for gn in doc["register"]:
        want.add("6 %s" % gn)
    for sw in registered["stall"]:
        if sw in doc["worlds"] or sw in doc["register"]:
            want.add("7 %s" % sw)
    want |= {"8", "11"}
    have = [c["name"] for c in doc["checks"]]
    if len(have) != len(set(have)):
        bad("%s: a check twice" % name)
    if set(have) != want:
        bad("%s: checks %s missing, %s extra" % (name, sorted(want - set(have)), sorted(set(have) - want)))
    for c in doc["checks"]:
        # reading 1, item 1: 11 and 12 pass where the statistic is at least its bound, the others |r| <= bound
        if c["name"].split()[0] in ("11", "12"):
            p = D(c["residual"]) >= D(c["bound"])
        else:
            p = abs(D(c["residual"])) <= D(c["bound"])
        if p != c["passes"] or not p:
            bad("%s: check %s does not pass (%s, %s)" % (name, c["name"], c["residual"], c["bound"]))
    if any(c["name"] == "11" for c in doc["checks"]):
        c11 = [c for c in doc["checks"] if c["name"] == "11"][0]
        ms = [D(r["margin"]) for r in doc["plants"] if r["class"] != "E"]
        if ms and D(c11["residual"]) != D(s40_(min(ms))):
            bad("%s: check 11's statistic is not the smallest margin" % name)
    # reading 1, item 6: planted_series keys <world>|<step>, each holding every series its plant's rows name
    for r in doc["plants"]:
        if r["plant"] in ("P2", "P4", "P6", "P7", "P9", "P14"):
            keys = [k for k in doc["planted_series"].get(r["plant"], {}) if k.split("|")[0] == r["world"]]
            if not keys or any(r["series"] not in doc["planted_series"][r["plant"]][k] for k in keys):
                bad("%s: planted_series %s %s lacks %s" % (name, r["plant"], r["world"], r["series"]))
    # reading 1, item 6: every step time n h present in plants_reported, the lists parallel
    for e in doc["plants_reported"]:
        run = [r for r in inputs["runs"] if r["name"] == e["run"]][0]
        h = Fraction(run["step"]["s"])
        n = Fraction(inputs["worlds"][run["world"]]["end_s"]) / h
        want_t = [float(h * i) for i in range(0, n.numerator + 1)]
        if e["times_s"] != want_t:
            bad("%s: plants_reported %s %s lacks a step time" % (name, e["plant"], e["ledger"]))
        if not (len(e["residual"]) == len(e["scale"]) == len(e["truncation"]) == len(e["times_s"])):
            bad("%s: plants_reported %s %s lists differ in length" % (name, e["plant"], e["ledger"]))
    # ---- plants: places, margins
    check_plants(name, doc, inputs, registered)
    check_reported_residuals(name, doc, inputs)
    return n_entries, doc


def check_reported_residuals(name, doc, inputs):
    """Each planted residual R_p recomputed apart (LAWS.md 11): at the outputs from the published series, and P3,
    P9 at every step time from the inputs alone."""
    E9 = D("1e-9")
    for e in doc["plants_reported"]:
        run = [r for r in inputs["runs"] if r["name"] == e["run"]][0]
        wn, block = run["world"], inputs["worlds"][run["world"]]
        h = Fraction(run["step"]["s"])
        times = [Fraction(t) for t in e["times_s"]]
        res = {t: D(v) for t, v in zip(times, e["residual"])}
        wd = doc["worlds"].get(wn)
        idx = {Fraction(t): i for i, t in enumerate(wd["times_s"])} if wd else {}

        def ser(y, t):
            s = wd["series"][y]
            i = idx[t]
            return (D(0), D(0)) if s["class"][i] == "E" else (D(s["value"][i]), D(s["accuracy"][i]))
        p = held_params(block) if block["rotor"]["turned"] or e["plant"] == "P5" else None
        worst = D(0)
        for t in times:
            r = res[t]
            if t == 0:
                if r != 0:
                    bad("%s: %s %s at t = 0 not 0" % (name, e["plant"], e["ledger"]))
                continue
            if e["plant"] == "P1" and t in idx:
                v, a = ser("drag_heat", t)
                if abs(r + v) > a + abs(v) * D("1e-38"):
                    bad("%s: P1 residual at %s" % (name, t))
            if e["plant"] == "P8" and t in idx:
                v, a = ser("theta", t)
                f = p["Nr"] / NF - 1
                if abs(r - v * f) > a * abs(f) + abs(v * f) * D("1e-38"):
                    bad("%s: P8 residual at %s" % (name, t))
            if e["plant"] == "P2":
                ps = doc["planted_series"]["P2"]["%s|%r" % (wn, float(h))]["external_work"]
                pi_ = {Fraction(x): j for j, x in enumerate(ps["times_s"])}
                if t in pi_:
                    v = D(ps["value"][pi_[t]])
                    if abs(r - 2 * v) > abs(v) * D("1e-38"):
                        bad("%s: P2 residual at %s" % (name, t))
            if e["plant"] == "P3":
                ion = block["ion"]
                js = d(block["population"]["capacity_fmol_s"]) / 20 * d(ion["start_mM"]["P"]) * (1 - p["x"].exp()) \
                    * NF / p["Nr"]
                ex = p["Theta"] * js * D(t.numerator) / D(t.denominator)
                if abs(r - ex) > abs(ex) * D("1e-38"):
                    bad("%s: P3 residual at %s" % (name, t))
            if e["plant"] == "P5" and t in idx:
                Dv, Da = ser("drag_heat", t)
                th, ta = ser("theta", t)
                tt = D(t.numerator) / D(t.denominator)
                sc = p["Nr"] * p["gamma"] * th * th / tt * E9
                tol = Da + p["Nr"] * p["gamma"] * 2 * abs(th) * ta / tt * E9 + (abs(Dv) + abs(sc)) * D("1e-38")
                if abs(r - (Dv - sc)) > tol:
                    bad("%s: P5 residual at %s" % (name, t))
        if e["plant"] == "P9":
            # the lag recomputed from the inputs: j_n = j+(w0 + r j_(n-1)) - j-(w0 + r j_(n-1)), j_0 = 0
            tau = d(block["torque_pN_nm"][0][1])
            w0 = -p["Theta"] * tau / p["kBT"]
            hd = D(h.numerator) / D(h.denominator)
            jprev, acc = D(0), D(0)
            for t in times[1:]:
                u = w0 + p["r"] * jprev
                jn = p["bp"] * (-p["lam"] * u).exp() - p["bm"] * ((1 - p["lam"]) * u).exp()
                acc += jn * (jprev - jn)
                jprev = jn
                ex = p["Nr"] * p["gamma"] * p["Theta"] ** 2 * hd * acc * E9
                if abs(res[t] - ex) > abs(ex) * D("1e-36") + D("1e-60"):
                    bad("%s: P9 residual at %s" % (name, t))
                    break
        if e["plant"] == "P7" and e["ledger"] == "material":
            blk = doc["planted_series"]["P7"]["%s|%r" % (wn, float(h))]
            ion = block["ion"]
            nN0 = d(ion["volumes_pL"]["N"]) * d(ion["start_mM"]["N"])
            Thnf = 2 * PI_ / d(block["population"]["steps_per_turn"]) * NF / d(block["rotor"]["count"])
            for j, x in enumerate(blk["turns"]["times_s"]):
                th_s, nN_s, tu_s = (D(blk[k]["value"][j]) for k in ("theta", "n_N", "turns"))
                ex = th_s - Thnf * (nN_s - nN0)
                # the strings' own resolution, one unit in the 40th digit of each, carried through the formula
                tol = D("1e-39") * (abs(th_s) + Thnf * abs(nN_s) + abs(tu_s)) + D("1e-60")
                if abs(tu_s - ex) > tol:
                    bad("%s: P7's planted turns at %s" % (name, x))
            ps = blk["reverse"]
            prev = D(0)
            for x, v in zip(ps["times_s"], ps["value"]):
                t = Fraction(x)
                if t in res and abs(res[t] - D(v)) > abs(D(v)) * D("1e-38"):
                    bad("%s: P7 material residual against the planted reverse record at %s" % (name, t))
            for t in times:
                if res[t] < prev:
                    bad("%s: P7 material residual not monotone" % name)
                    break
                prev = res[t]


def check_held_world(name, wn, block, wd, cd):
    p = held_params(block)
    segs = segs_of(block)
    if len(cd["segments"]) != len(segs):
        bad("%s %s: segments" % (name, wn))
    rates = []
    for k, (t0, t1, tau, lk) in enumerate(segs):
        rt, root = held_rates(p, tau)
        rates.append(rt)
        sg = cd["segments"][k]
        if Fraction(sg["from_s"]) != t0 or Fraction(sg["to_s"]) != t1:
            bad("%s %s: segment %d times" % (name, wn, k))
        if p["turned"]:
            j_pub = D(sg["j_star"])
            if abs(j_pub - root["j"]) > abs(root["j"]) * D("1e-38") + D("1e-45") * (root["jp"] + root["jm"]):
                bad("%s %s seg %d: j_star %s against bisection %s" % (name, wn, k, j_pub, root["j"]))
            # rate_error by LAWS.md 9.2 from the file's own root quantities (C0's tolerance)
            js, eb, jp, jm = D(sg["j_star"]), D(sg["e_bar"]), D(sg["j_plus"]), D(sg["j_minus"])
            w0 = D(sg["w"]) - p["r"] * js
            Th, Nr, r, lam, kBT = p["Theta"], p["Nr"], p["r"], p["lam"], p["kBT"]
            E9 = D("1e-9")
            forms = {
                "theta": ((Th, Th), (0, 0), (0, 0)), "omega": ((Th, Th), (0, 0), (0, 0)),
                "drag_heat": ((Nr * p["gamma"] * Th * Th * (2 * abs(js) + eb) * E9,
                               Nr * p["gamma"] * Th * Th * (2 * abs(js) + eb) * E9), (0, 0), (0, 0)),
                "external_work": ((Nr * abs(d(tau)) * Th * E9,) * 2, (0, 0), (0, 0)),
                "population_work": ((Nr * kBT * (abs(w0 + 2 * r * js) + r * eb) * E9,
                                     Nr * kBT * (abs(w0) + 2 * r * abs(js) + r * eb) * E9), (0, 0), (0, 0)),
                "kinetic_heat": ((Nr * kBT * (abs(p["x"] + w0 + 2 * r * js) + r * eb) * E9,
                                  Nr * kBT * (abs(p["x"]) + abs(w0) + 2 * r * abs(js) + r * eb) * E9), (0, 0),
                                 (0, 0)),
                "forward": ((Nr / NF * lam * r * jp * (1 + 2 * lam * r * eb),) * 2, (Nr / NF * jp,) * 2, (0, 0)),
                "reverse": ((Nr / NF * (1 - lam) * r * jm * (1 + 2 * (1 - lam) * r * eb),) * 2, (0, 0),
                            (Nr / NF * jm,) * 2)}
            for y, (al, bpl, bmi) in forms.items():
                re = sg["rate_error"][y]
                for key, (val, mag) in (("alpha", al), ("beta_plus", bpl), ("beta_minus", bmi)):
                    if abs(D(re[key]) - D(val)) > D("1e-30") * D(mag):
                        bad("%s %s seg %d: rate_error %s %s" % (name, wn, k, y, key))
            ebar = (D(2) ** -52) * abs(D(sg["j_free"])) * D(sg["f_prime"]) + U * (
                4 * abs(js) + 2052 * jp + 2052 * jm)
            if abs(ebar - eb) > eb * D("1e-35"):
                bad("%s %s seg %d: e_bar" % (name, wn, k))
    # values and scales from this check's own rates
    for y, s in wd["series"].items():
        for i, t in enumerate(wd["times_s"]):
            if s["class"][i] == "E":
                continue
            tq = Fraction(t)
            if y == "omega":
                v = rates[seg_at(segs, tq)]["omega"]
                sc = abs(v)
            else:
                v = D(0)
                sc = D(0)
                for (t0, t1, _, _), rt in zip(segs, rates):
                    hi = min(t1, tq)
                    if hi > t0:
                        dt = D((hi - t0).numerator) / D((hi - t0).denominator)
                        v += rt[y] * dt
                        sc += abs(rt[y]) * dt
            acc = D(s["accuracy"][i])
            tol = acc + D("1e-44") * sc
            if abs(D(s["value"][i]) - v) > tol:
                bad("%s %s %s t=%s: value %s against %s" % (name, wn, y, t, s["value"][i], v))
            if abs(D(s["scale"][i]) - sc) > tol + abs(sc) * D("1e-39"):
                bad("%s %s %s t=%s: scale" % (name, wn, y, t))


def check_pool_world(name, wn, block, wd, cd):
    s = wd["series"]
    ts = [Fraction(t) for t in wd["times_s"]]
    ion = block["ion"]
    with localcontext() as c:
        c.prec = 120
        VP, VN = d(ion["volumes_pL"]["P"]), d(ion["volumes_pL"]["N"])
        nP0, nN0 = VP * d(ion["start_mM"]["P"]), VN * d(ion["start_mM"]["N"])
    T = d(block["temperature_K"])
    kBT = KB * T * D(10) ** 21
    RT = kBT * D("1e-9") * NF
    F = NA * QE
    C = d(block["membrane"]["capacitance_pF"])
    V0 = d(block["membrane"]["start_voltage_mV"])
    z = d(ion["valence"])
    pop = block["population"]
    Nr = d(block["rotor"]["count"])
    gamma = gamma_of(block["rotor"])
    Th = 2 * PI_ / d(pop["steps_per_turn"])
    r = Th * Th * gamma / kBT
    lam, zeta, kappa = d(pop["load_share"]), d(pop["voltage_share"]), d(pop["capacity_fmol_s"])
    segs = segs_of(block)

    def val(y, i):
        return D(0) if s[y]["class"][i] == "E" else D(s[y]["value"][i])

    def acc(y, i):
        return D(0) if s[y]["class"][i] == "E" else D(s[y]["accuracy"][i])

    def root_terms(m, k):
        _, _, tau, lk = segs[k]
        nP, nN = nP0 - m, nN0 + m
        cP, cN = nP / VP, nN / VN
        V = V0 - z * F * m / C
        psi = QE * D("1e-3") * V / (KB * T)
        bp = kappa * cP * (zeta * z * psi).exp() * NF / Nr
        bm = kappa * cN * (-(1 - zeta) * z * psi).exp() * NF / Nr
        w0 = -Th * d(tau) / kBT
        j = bisect_root(bp, bm, w0, r, lam, digits=50)
        u = w0 + r * j
        jp, jm = bp * (-lam * u).exp(), bm * ((1 - lam) * u).exp()
        jf = bp * (-lam * w0).exp() - bm * ((1 - lam) * w0).exp()
        fp = 1 + r * (lam * jp + (1 - lam) * jm)
        return {"j_free_fprime": abs(jf) * fp, "j_star": abs(j), "j_plus": jp, "j_minus": jm, "w": abs(u)}
    # the identities on the published strings, within their accuracies
    for i, t in enumerate(ts):
        nP, nN = val("n_P", i), val("n_N", i)
        mat = abs(nP + nN - nP0 - nN0)
        if mat > acc("n_P", i) + acc("n_N", i) + D("1e-45"):
            bad("%s %s t=%s: material identity on the strings" % (name, wn, t))
        th = val("theta", i)
        turns = abs(th - Th * NF / Nr * (nN - nN0))
        if turns > acc("theta", i) + Th * NF / Nr * acc("n_N", i) + D("1e-40") * (abs(th) + D("1e-30")):
            bad("%s %s t=%s: turns on the strings" % (name, wn, t))
        en = abs(val("population_work", i) + val("external_work", i) - val("drag_heat", i))
        if en > acc("population_work", i) + acc("external_work", i) + acc("drag_heat", i) + D("1e-50"):
            bad("%s %s t=%s: rotor energy on the strings" % (name, wn, t))
        V = val("V_PN", i)
        if abs(V - (V0 - z * F * (nN - nN0) / C)) > acc("V_PN", i) + z * F / C * acc("n_N", i) + D("1e-40"):
            bad("%s %s t=%s: V_PN against the moved charge" % (name, wn, t))
    # start, max, max_state, m_variation (C0)
    st = cd["start"]
    rt0 = root_terms(D(0), 0)
    for key in ("j_free_fprime", "j_star", "j_plus", "j_minus"):
        if abs(D(st[key]) - rt0[key]) > D("1e-30") * rt0[key]:
            bad("%s %s: start %s" % (name, wn, key))
    mx, ms = cd["max"], cd["max_state"]
    idx = {t: i for i, t in enumerate(ts)}
    mvar = D(0)
    for k, (t0, t1, tau, lk) in enumerate(segs):
        mvar += abs(val("n_P", idx[t1]) - val("n_P", idx[t0]))
    if abs(D(mx["m_variation"]) - mvar) > D("1e-38") * mvar + 4 * max(acc("n_P", i) for i in range(len(ts))):
        bad("%s %s: m_variation" % (name, wn))
    for key in ("j_free_fprime", "j_star", "j_plus", "j_minus", "w"):
        k = ms[key]["segment"]
        m = D(ms[key]["m"])
        t0, t1, tau, lk = segs[k]
        if lk == 1:
            bad("%s %s: max_state %s inside the lock" % (name, wn, key))
        ma, mb = nP0 - val("n_P", idx[t0]), nP0 - val("n_P", idx[t1])
        lo, hi = min(ma, mb), max(ma, mb)
        tol_m = acc("n_P", idx[t0]) + acc("n_P", idx[t1])
        if not (lo - tol_m <= m <= hi + tol_m):
            bad("%s %s: max_state %s outside its segment's range" % (name, wn, key))
        rv = root_terms(m, k)[key]
        if abs(D(mx[key]) - rv) > D("1e-30") * rv:
            bad("%s %s: max %s against its state" % (name, wn, key))
    one40 = lambda x: abs(x) * D("1e-39")
    for key in ("j_free_fprime", "j_star", "j_plus", "j_minus"):
        if D(mx[key]) < D(st[key]) - one40(D(st[key])) * 2:
            bad("%s %s: max %s below start" % (name, wn, key))
    for i, t in enumerate(ts):
        k = seg_at(segs, t)
        _, _, tau, lk = segs[k]
        if lk == 1:
            continue
        om = val("omega", i)
        js = abs(om) / Th
        ws = Th * abs(gamma * om - d(tau)) / kBT
        if D(mx["j_star"]) < js - acc("omega", i) / Th - one40(js) * 2:
            bad("%s %s: max j_star below an output" % (name, wn))
        if D(mx["w"]) < ws - Th * gamma * acc("omega", i) / kBT - one40(ws) * 2:
            bad("%s %s: max w below an output" % (name, wn))
    # scales of arm 4 from the file's own values at the segments' ends
    for y in s:
        run = D(0)
        for i, t in enumerate(ts):
            if s[y]["class"][i] == "E":
                continue
            sc = D(s[y]["scale"][i])
            if t == 0:
                ex = abs(val(y, i))
            elif y == "omega":
                ex = abs(val(y, i))
            elif y in ("n_P", "n_N"):
                ex = max(abs(val(y, j)) for j in range(i + 1))
            else:
                ex = D(0)
                for (t0, t1, _, _) in segs:
                    if t0 >= t:
                        break
                    ex += abs(val(y, idx[min(t1, t)]) - val(y, idx[t0]))
            if abs(sc - ex) > 8 * max(acc(y, j) for j in range(i + 1)) + D("1e-39") * ex:
                bad("%s %s %s t=%s: scale" % (name, wn, y, t))


def check_register(name, gn, block, gd):
    reg = block["register"]
    A, w, sg, lm, k0 = (d(reg[k]) for k in ("drive_kBT", "load_kBT", "drive_share", "load_share", "rate_per_s"))
    T, M = d(block["end_s"]), d(reg["lanes"])
    mup = k0 * (sg * A - lm * w).exp() * T
    mum = k0 * (-(1 - sg) * A + (1 - lm) * w).exp() * T
    ex = {"mu_plus": mup, "mu_minus": mum, "affinity": A - w,
          "ratio_se": (1 / (M * mup) + 1 / (M * mum)).sqrt()}
    for k, v in ex.items():
        if abs(D(gd[k]) - v) > abs(v) * D("1e-38") + D("1e-50"):
            bad("%s %s: register %s" % (name, gn, k))
    for key, (m, v, m4) in {"forward": (mup, mup, mup + 3 * mup * mup), "reverse": (mum, mum, mum + 3 * mum * mum),
                            "net": (mup - mum, mup + mum, (mup + mum) + 3 * (mup + mum) ** 2)}.items():
        for k, val in (("mean", m), ("var", v), ("mu4", m4)):
            if abs(D(gd[key][k]) - val) > abs(val) * D("1e-38"):
                bad("%s %s: register %s %s" % (name, gn, key, k))


EXPECTED_ROWS = {
    "P1": ["population_work"], "P2": ["omega", "theta", "forward", "reverse", "external_work", "population_work",
                                      "kinetic_heat"],
    "P3": ["theta"], "P5": ["drag_heat"], "P7": ["n_P", "n_N", "V_PN", "turns"], "P8": ["theta"], "P9": ["theta"],
    "P10": ["theta", "drag_heat"], "P11": ["material", "n_P"], "P12": ["turns", "theta"],
    "P13": ["rotor_energy", "drag_heat"], "P14": ["n_N", "V_PN", "theta"], "P15": ["theta"], "P16": ["theta"],
    "P17": ["theta"], "P18": ["supplied_drive_hi", "supplied_drive_lo", "supplied_load_lo", "supplied_load_hi"],
    "P19": ["final"], "P20": ["reservoir_work", "heat"], "P21": ["ratio"]}


def check_plants(name, doc, inputs, places):
    rows = doc["plants"]
    keys = ["plant", "check", "series", "class", "world", "step_s", "time_s", "honest", "planted", "distance",
            "expected_tolerance", "margin", "no_margin", "expected_count", "planted_order"]
    for r in rows:
        for k in keys:
            if k not in r:
                bad("%s: plant row lacks %s" % (name, k))
        if r["class"] == "E":
            if r["expected_tolerance"] != "0" or r["margin"] is not None or r["no_margin"] is not True:
                bad("%s: E row form %s" % (name, r["plant"]))
            if D(r["distance"]) == 0 or r["expected_count"] is None or D(r["expected_count"]) < 1:
                bad("%s: E row distance or count %s" % (name, r["plant"]))
        else:
            m = D(r["distance"]) / D(r["expected_tolerance"])
            if abs(m - D(r["margin"])) > m * D("1e-38") or m < 10:
                bad("%s: margin %s %s %s" % (name, r["plant"], r["series"], r["margin"]))
            if r["class"] == "Z" and D(r["expected_tolerance"]) != 6:
                bad("%s: Z row tolerance" % name)
        if r["plant"] == "P14" and (r["planted_order"] is None or D(r["planted_order"]) > D("1.25")):
            bad("%s: P14 order" % name)
    # every place: engine plants by their runs, the others by their places
    arm = doc["arm"]
    warm = {}
    for rr in inputs["runs"]:
        warm.setdefault(rr["world"], rr["arm"])
    want = []
    for rr in inputs["runs"]:
        if rr["role"] == "plant" and (arm == 0 or rr["arm"] == arm):
            pid = rr["plant"]
            series = EXPECTED_ROWS.get(pid)
            if pid == "P4":
                series = ["omega", "theta", "drag_heat", "population_work", "kinetic_heat", "forward", "reverse"]
                if any(v != 0 for _, v in inputs["worlds"][rr["world"]]["torque_pN_nm"]):
                    series.append("external_work")
            if pid == "P6":
                series = (["omega", "theta", "drag_heat", "population_work", "kinetic_heat", "forward", "reverse"]
                          if inputs["worlds"][rr["world"]]["rotor"]["turned"] else
                          ["omega", "theta", "drag_heat", "external_work"])
            want += [(pid, rr["world"], y) for y in series]
    rec = {"P10": [places["P10"][0]], "P11": [places["S_record"][0]], "P12": [places["S_record"][0]],
           "P13": [places["S_record"][0]], "P15": [places["S_record"][0]], "P14": [places["P14"]],
           "P16": [places["P14"]], "P17": [places["P17"][0]], "P18": [places["register_e"]],
           "P19": [places["register_e"]], "P20": [places["register_e"]], "P21": places["P21"]}
    for pid, wl in rec.items():
        for wn in wl:
            if arm == 0 or warm.get(wn) == arm:
                want += [(pid, wn, y) for y in EXPECTED_ROWS[pid]]
    have = [(r["plant"], r["world"], r["series"]) for r in rows]
    if sorted(have) != sorted(want):
        bad("%s: plant rows %s missing, %s extra" % (name, sorted(set(want) - set(have)),
                                                    sorted(set(have) - set(want))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    from write_references import REGISTERED_PLACES, INVENTED_PLACES     # the places only
    raw = open(SPEC_INPUTS, "rb").read()
    inputs = json.loads(raw, object_pairs_hook=no_dupes)
    sha = hashlib.sha256(raw).hexdigest()
    rawi = open(os.path.join(a.out, "inputs_invented.json"), "rb").read()
    inv = json.loads(rawi, object_pairs_hook=no_dupes)
    shai = hashlib.sha256(rawi).hexdigest()
    total = 0
    files = [("reference_invented.json", inv, shai, 0, INVENTED_PLACES)] + [
        ("reference_arm%d.json" % k, inputs, sha, k, REGISTERED_PLACES) for k in (3, 4, 5, 6)]
    for fn, inp, s, arm, pl in files:
        p = os.path.join(a.out, fn)
        if not os.path.exists(p):
            print("absent: %s" % fn)
            continue
        n, _ = check_file(p, inp, s, arm, pl)
        total += n
        print("%s: %d world entries read" % (fn, n))
    if PROBLEMS:
        print("SELF-CHECK FOUND %d PROBLEMS" % len(PROBLEMS))
        for q in PROBLEMS[:200]:
            print("  " + q)
        sys.exit(1)
    print("self-check passes")


if __name__ == "__main__":
    main()
