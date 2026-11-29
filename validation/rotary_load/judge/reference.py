"""A reference file (SPEC.md section 6) and C0 (CRITERIA.md section 4), in decimal.

C0 reads the file, recomputes at the judge's precision (90 digits, never binary64), and refuses a file on
each rule of CRITERIA.md section 4. Each refusal carries a code, so that the self-test T16 maps one to one.
The judge forms every class from SPEC.md section 4 and every E_y from the root's quantities; the published
classes and coefficients are only C0's to check.
"""

import bisect
import math
from decimal import Decimal, InvalidOperation
from fractions import Fraction

from . import jsonio
from . import laws
from . import plantdefs
from .dec import D, U, ZERO, ONE, unit40, frac, fdec, is_number
from .registry import ACCUM

KIND = "rotary-load reference, version 1"
TOP_KEYS = ("kind", "arm", "inputs_sha256", "constants", "worlds", "cases", "register", "plants",
            "plants_reported", "planted_series", "checks", "reported", "provenance")
ROOT_KEYS = ("j_star", "j_free", "j_plus", "j_minus", "f_prime", "e_bar", "omega", "w", "X")
MAX_KEYS = ("j_free_fprime", "j_star", "j_plus", "j_minus", "w", "m_variation")
ROOT_TERMS = ("j_free_fprime", "j_star", "j_plus", "j_minus", "w")
START_KEYS = ("j_free_fprime", "j_star", "j_plus", "j_minus")
REG_KEYS = ("mu_plus", "mu_minus", "affinity", "forward", "reverse", "net", "ratio_se")
MOM_KEYS = ("mean", "var", "mu4")
PLANT_ROW_KEYS = ("plant", "check", "series", "class", "world", "step_s", "time_s", "honest", "planted",
                  "distance", "expected_tolerance", "margin", "no_margin", "expected_count", "planted_order")
REPORTED_KEYS = ("plant", "run", "ledger", "times_s", "residual", "scale", "truncation")
CLASSES = ("E", "R", "S", "Z")
COEFF_REL = Decimal("1e-30")  # CRITERIA.md section 4: 10**-30 of the magnitude the formula's terms add to
SCALE_REL = Decimal("1e-37")  # the case values' rounding, several 40-digit factors (one unit in the 40th)
ACC_BOUND_ROOT = Decimal("1e-38")  # a closed form or a root (arms 3 and 5)
ACC_BOUND_TRAJ = Decimal("1e-30")  # arm 4's trajectories and integrals
ACC_FLOOR = Decimal("5e-39")  # reading 2, item 8: every accuracy's floor, of max(scale, |value|)


def accuracy_limit(arm, scale, value):
    """The largest accuracy C0 admits: CRITERIA.md section 4's bound times the scale, or reading 2's floor of
    5e-39 of max(scale, |value|) where the floor lies above it (an arm 4 voltage that has barely moved)."""
    bound = ACC_BOUND_TRAJ if arm == 4 else ACC_BOUND_ROOT
    return max(bound * scale, ACC_FLOOR * max(scale, abs(value)))
TIME_EPS = 1e-12
CHECKS_GE = {"11", "12"}  # a margin at least 10, a ratio at least one half (SPEC.md section 8)


class Refused(Exception):
    pass


class RefWorld:
    def __init__(self, world):
        self.world = world
        self.times = []
        self.tindex = {}
        self.series = {}  # name -> dict(cls=[...], value=[...], acc=[...], scale=[...])

    def get(self, series, tf):
        i = self.tindex.get(tf)
        s = self.series.get(series)
        if i is None or s is None:
            return None
        return s["cls"][i], s["value"][i], s["acc"][i], s["scale"][i]


class Reference:
    def __init__(self, path, arm):
        self.path = path
        self.arm = arm
        self.refusals = []  # (code, detail)
        self.flags = []
        self.worlds = {}
        self.cases = {}
        self.register = {}
        self.plants = []
        self.plants_reported = []
        self.planted_series = {}
        self.checks = []
        self.sha256 = None
        self.doc = None

    @property
    def ok(self):
        return not self.refusals

    def refuse(self, code, detail):
        self.refusals.append((code, detail))

    def flag(self, detail):
        self.flags.append(detail)

    # ----- what the judge reads -----
    def entry(self, world, series, tf):
        rw = self.worlds.get(world)
        return rw.get(series, tf) if rw else None

    def case_segments(self, world):
        c = self.cases.get(world)
        return c["segments"] if c else None

    def case(self, world):
        return self.cases.get(world)

    def reg(self, world):
        return self.register.get(world)

    def reported(self, plant, run, role):
        names = plantdefs.role_names(role)
        for e in self.plants_reported:
            if e["plant"] == plant and e["run"] == run and e["ledger"] in names:
                return e
        return None

    def planted(self, plant, world, h):
        d = self.planted_series.get(plant)
        if not d:
            return None
        for key, val in d.items():
            w, _, st = key.partition("|")
            if w != world:
                continue
            try:
                if h is None and st in ("", "None", "null"):
                    return val
                if h is not None and Fraction(float(st)) == Fraction(float(h)):
                    return val
            except ValueError:
                continue
        return None


def _dec(ref, v, where):
    if not isinstance(v, str):
        raise Refused(("missing_key", "%s: not a decimal string" % where))
    try:
        d = Decimal(v)
    except InvalidOperation:
        raise Refused(("missing_key", "%s: not a decimal string" % where))
    if not d.is_finite():
        raise Refused(("missing_key", "%s: not finite" % where))
    return d


def _need(obj, key, where):
    if not isinstance(obj, dict) or key not in obj:
        raise Refused(("missing_key", "%s lacks %s" % (where, key)))
    return obj[key]


def run_c0(path, arm, registry, mode, invented=False, places=None):
    """C0 on one reference file. arm is the file's arm (3 to 6), or 0 for reference_invented.json, which holds
    every world of its registry. Returns a Reference; ref.ok is False when C0 refuses the file."""
    ref = Reference(path, arm)
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        ref.refuse("missing_key", "unreadable: %s" % exc)
        return ref
    ref.sha256 = jsonio.sha256_bytes(raw)
    res = jsonio.parse_bytes(raw)
    if not res.ok:
        ref.refuse("missing_key", res.error)
        return ref
    if res.has_dups:
        ref.refuse("duplicate_key", "a key repeated")
    doc = jsonio.plain(res.obj)
    ref.doc = doc
    try:
        _c0_body(ref, doc, arm, registry, mode, invented, places)
    except Refused as r:
        ref.refuse(*r.args[0])
    except (KeyError, TypeError, ValueError, IndexError, InvalidOperation, ArithmeticError) as exc:
        ref.refuse("missing_key", "malformed: %s: %s" % (type(exc).__name__, exc))
    return ref


def _c0_body(ref, doc, arm, registry, mode, invented, places=None):
    if not isinstance(doc, dict):
        raise Refused(("missing_key", "not an object"))
    for k in TOP_KEYS:
        if k not in doc:
            ref.refuse("missing_key", "lacks top-level %s" % k)
    if ref.refusals:
        raise Refused(ref.refusals.pop())
    if doc["kind"] != KIND:
        ref.refuse("kind", "kind departs")
    if not (isinstance(doc["arm"], int) and not isinstance(doc["arm"], bool) and doc["arm"] == arm):
        ref.refuse("arm", "arm departs")
    if doc["inputs_sha256"] != registry.sha256:
        ref.refuse("inputs_sha256", "another inputs_sha256")
    consts = doc["constants"]
    if not isinstance(consts, dict):
        ref.refuse("missing_key", "constants is not an object")
    else:
        for k, lit in laws.CONSTANT_LITERALS.items():
            v = consts.get(k)
            if v is None:
                ref.refuse("missing_key", "constants lacks %s" % k)
                continue
            try:
                if not isinstance(v, str) or Decimal(v) != Decimal(lit):
                    ref.refuse("constants", "constant %s is not LAWS.md section 0's literal" % k)
            except InvalidOperation:
                ref.refuse("constants", "constant %s is not a decimal" % k)
    worlds = [w for w in registry.worlds.values() if arm == 0 or w.arm == arm]
    for w in worlds:
        _guard(ref, _check_world, ref, doc, w)
    _guard(ref, _check_checks, ref, doc, worlds)
    _guard(ref, _check_plants, ref, doc, registry, arm, mode, places)
    _guard(ref, _check_reported, ref, doc, registry, arm)
    _guard(ref, _check_planted_series, ref, doc, registry, arm, mode, places)
    if not isinstance(doc["reported"], list):
        ref.refuse("missing_key", "reported is not a list")
    if not isinstance(doc["provenance"], dict):
        ref.refuse("missing_key", "provenance is not an object")


def _guard(ref, fn, *args):
    try:
        fn(*args)
    except Refused as r:
        ref.refuse(*r.args[0])
    except (KeyError, TypeError, ValueError, IndexError, InvalidOperation, ArithmeticError) as exc:
        ref.refuse("missing_key", "malformed in %s: %s: %s" % (fn.__name__, type(exc).__name__, exc))


# ---------------------------------------------------------------- worlds and cases

def _check_world(ref, doc, w):
    if w.is_register:
        _check_register(ref, doc, w)
        return
    wd = _need(doc["worlds"], w.name, "worlds")
    times = _need(wd, "times_s", "worlds[%s]" % w.name)
    outs = [t for _, t in w.outputs]
    if not (isinstance(times, list) and len(times) == len(outs)
            and all(is_number(a) and float(a) == float(b) for a, b in zip(times, outs))):
        raise Refused(("missing_key", "worlds[%s].times_s is not the world's outputs" % w.name))
    rw = RefWorld(w)
    rw.times = [frac(float(t)) for t in times]
    rw.tindex = {f: i for i, (f, _) in enumerate(w.outputs)}
    ser = _need(wd, "series", "worlds[%s]" % w.name)
    n = len(outs)
    for s in w.series:
        sd = _need(ser, s, "worlds[%s].series" % w.name)
        lists = {}
        for key in ("class", "value", "accuracy", "scale"):
            v = _need(sd, key, "worlds[%s].series[%s]" % (w.name, s))
            if not (isinstance(v, list) and len(v) == n):
                raise Refused(("missing_key", "worlds[%s].series[%s].%s is not a list of every output"
                               % (w.name, s, key)))
            lists[key] = v
        cls = lists["class"]
        val = [_dec(ref, x, "%s/%s/value" % (w.name, s)) for x in lists["value"]]
        acc = [_dec(ref, x, "%s/%s/accuracy" % (w.name, s)) for x in lists["accuracy"]]
        sca = [_dec(ref, x, "%s/%s/scale" % (w.name, s)) for x in lists["scale"]]
        rw.series[s] = {"cls": cls, "value": val, "acc": acc, "scale": sca}
        for i, (tf, _) in enumerate(w.outputs):
            c = cls[i]
            if c not in CLASSES:
                ref.refuse("class_outside", "%s %s t=%s: class %r" % (w.name, s, float(tf), c))
                continue
            rule = w.entry_class(s, tf)
            if c != rule:
                ref.refuse("class_rule", "%s %s t=%s: class %s, SPEC.md section 4 gives %s"
                           % (w.name, s, float(tf), c, rule))
            if c == "E":
                if val[i] != 0 or acc[i] != 0 or sca[i] != 0:
                    ref.refuse("e_nonzero", "%s %s t=%s: an E entry whose value, accuracy or scale is not 0"
                               % (w.name, s, float(tf)))
            else:
                if sca[i] == 0:
                    ref.refuse("zero_scale", "%s %s t=%s: a non-E entry of zero scale" % (w.name, s, float(tf)))
                if acc[i] < 0 or acc[i] > accuracy_limit(w.arm, sca[i], val[i]):
                    ref.refuse("accuracy", "%s %s t=%s: accuracy above its bound" % (w.name, s, float(tf)))
    ref.worlds[w.name] = rw
    case = _need(doc["cases"], w.name, "cases")
    if w.arm == 4:
        _check_case_pools(ref, w, rw, case)
        _check_scales_pools(ref, w, rw)
    else:
        segs = _check_case_held(ref, w, case)
        _check_scales_held(ref, w, rw, segs)


def _check_case_held(ref, w, case):
    for k in ("segments", "max", "max_state", "start"):
        _need(case, k, "cases[%s]" % w.name)
    if case["max"] is not None or case["max_state"] is not None or case["start"] is not None:
        ref.refuse("missing_key", "cases[%s]: max, max_state and start are null in arms 3 and 5" % w.name)
    segs = case["segments"]
    tsegs = w.torque_segments
    if not (isinstance(segs, list) and len(segs) == len(tsegs)):
        raise Refused(("missing_key", "cases[%s].segments: one per torque segment" % w.name))
    out = []
    for k, (sd, ts) in enumerate(zip(segs, tsegs)):
        where = "cases[%s].segments[%d]" % (w.name, k)
        fs = _need(sd, "from_s", where)
        to = _need(sd, "to_s", where)
        if not (is_number(fs) and is_number(to) and float(fs) == float(ts.start) and float(to) == float(ts.end)):
            raise Refused(("missing_key", "%s: from_s and to_s are not the schedule's segment" % where))
        q = {"from": ts.start, "to": ts.end, "torque": D(ts.torque)}
        if w.turned:
            for key in ROOT_KEYS:
                q[key] = _dec(ref, _need(sd, key, where), "%s.%s" % (where, key))
            re_ = _need(sd, "rate_error", where)
            if not isinstance(re_, dict):
                raise Refused(("missing_key", "%s.rate_error is not an object" % where))
            ebar = laws.e_bar(abs(q["j_free"]) * q["f_prime"], abs(q["j_star"]), q["j_plus"], q["j_minus"])
            q["ebar_judge"] = ebar
            em = abs(q["j_free"]) * q["f_prime"] * Decimal(2) ** -52 + U * (4 * abs(q["j_star"]) + 2052 * q["j_plus"]
                                                                            + 2052 * q["j_minus"])
            if abs(q["e_bar"] - ebar) > COEFF_REL * em:
                ref.flag("%s: e_bar departs from LAWS.md 9.1 at the ceilings; the judge uses its own" % where)
            for s in w.series:
                cd = _need(re_, s, "%s.rate_error" % where)
                pub = [_dec(ref, _need(cd, key, "%s.rate_error[%s]" % (where, s)), "%s.rate_error[%s].%s"
                            % (where, s, key)) for key in ("alpha", "beta_plus", "beta_minus")]
                (a, bp, bm), (ma, mbp, mbm) = laws.rate_error_coefficients(s, w, q, ts.torque, ebar)
                for name, p, f, m in (("alpha", pub[0], a, ma), ("beta_plus", pub[1], bp, mbp),
                                      ("beta_minus", pub[2], bm, mbm)):
                    if abs(p - f) > COEFF_REL * m:
                        ref.refuse("rate_error", "%s: rate_error[%s].%s other than LAWS.md 9.2 gives"
                                   % (where, s, name))
        else:
            q["omega"] = _dec(ref, _need(sd, "omega", where), "%s.omega" % where)
            for key in ROOT_KEYS:
                if key != "omega" and sd.get(key, None) is not None:
                    ref.refuse("missing_key", "%s: a free rotor's root keys are null" % where)
            re_ = sd.get("rate_error")
            if isinstance(re_, dict):
                for s, cd in re_.items():
                    if isinstance(cd, dict):
                        for key in ("alpha", "beta_plus", "beta_minus"):
                            v = cd.get(key)
                            if v is not None and _dec(ref, v, where) != 0:
                                ref.refuse("rate_error", "%s: a free rotor's E_y is zero" % where)
        out.append(q)
    ref.cases[w.name] = {"segments": out, "max": None, "max_state": None, "start": None}
    return out


def _check_scales_held(ref, w, rw, segs):
    rates = []
    for q, ts in zip(segs, w.torque_segments):
        rates.append(laws.segment_rates(w, q, ts.torque))
    for s in w.series:
        sd = rw.series[s]
        for i, (tf, _) in enumerate(w.outputs):
            if sd["cls"][i] == "E" or w.entry_class(s, tf) == "E":
                continue
            pub = sd["scale"][i]
            if s == "omega":
                k = w.segment_at(tf, merged=False).index
                om = segs[k]["omega"]
                exp = abs(om)
                tol = sd["acc"][i] + unit40(pub) + unit40(om)
            else:
                exp = ZERO
                for k, ts in enumerate(w.torque_segments):
                    ov = ts.overlap(tf)
                    if ov:
                        exp += abs(rates[k][s]) * fdec(ov)
                tol = sd["acc"][i] + unit40(pub) + SCALE_REL * exp
            if abs(pub - exp) > tol:
                ref.refuse("scale_formula", "%s %s t=%s: a scale other than LAWS.md 9.3 gives"
                           % (w.name, s, float(tf)))


def _vals(rw, s):
    return rw.series[s]["value"], rw.series[s]["acc"]


def _check_scales_pools(ref, w, rw):
    idx = rw.tindex
    for s in w.series:
        val, acc = _vals(rw, s)
        sca = rw.series[s]["scale"]
        cls = rw.series[s]["cls"]
        for i, (tf, _) in enumerate(w.outputs):
            if cls[i] == "E" or w.entry_class(s, tf) == "E":
                continue
            pub = sca[i]
            if tf == 0 or s == "omega":
                exp = abs(val[i])
                tol = acc[i] + unit40(val[i]) + unit40(pub)
            elif s in ("n_P", "n_N"):
                best, bi = ZERO, i
                for j, (tj, _) in enumerate(w.outputs):
                    if tj <= tf and abs(val[j]) >= best:
                        best, bi = abs(val[j]), j
                exp = best
                tol = acc[bi] + unit40(val[bi]) + unit40(pub)
            else:
                exp = ZERO
                tol = unit40(pub)
                ok = True
                for seg in w.segments:
                    if seg.start >= tf:
                        break
                    a, b = seg.start, min(tf, seg.end)
                    ia, ib = idx.get(a), idx.get(b)
                    if ia is None or ib is None:
                        ok = False
                        break
                    exp += abs(val[ib] - val[ia])
                    tol += acc[ia] + acc[ib] + unit40(val[ia]) + unit40(val[ib])
                if not ok:
                    ref.flag("%s %s t=%s: a segment's end is not an output; scale not recomputed"
                             % (w.name, s, float(tf)))
                    continue
            if abs(pub - exp) > tol:
                ref.refuse("scale_formula", "%s %s t=%s: a scale other than LAWS.md 9.3 gives"
                           % (w.name, s, float(tf)))


def _check_case_pools(ref, w, rw, case):
    where = "cases[%s]" % w.name
    for k in ("segments", "max", "max_state", "start"):
        _need(case, k, where)
    if case["segments"] is not None:
        ref.refuse("missing_key", "%s.segments is null in arm 4" % where)
    mx = case["max"]
    ms = case["max_state"]
    st = case["start"]
    mxd = {k: _dec(ref, _need(mx, k, where + ".max"), "%s.max.%s" % (where, k)) for k in MAX_KEYS}
    std = {k: _dec(ref, _need(st, k, where + ".start"), "%s.start.%s" % (where, k)) for k in START_KEYS}
    msd = {}
    for k in ROOT_TERMS:
        e = _need(ms, k, where + ".max_state")
        m = _dec(ref, _need(e, "m", "%s.max_state.%s" % (where, k)), "%s.max_state.%s.m" % (where, k))
        seg = _need(e, "segment", "%s.max_state.%s" % (where, k))
        if not (isinstance(seg, int) and not isinstance(seg, bool)):
            raise Refused(("missing_key", "%s.max_state.%s.segment is not an integer" % (where, k)))
        msd[k] = (m, seg)
    ref.cases[w.name] = {"segments": None, "max": mxd, "max_state": msd, "start": std}
    lam = w.lam
    # The start: the root at the declared start state, under the controls in force at t = 0.
    seg0 = w.segments[0]
    if seg0.lock == 1:
        for k in START_KEYS:
            if std[k] != 0:
                ref.refuse("start", "%s: start.%s is not zero under a lock" % (where, k))
    else:
        res = laws.root_pools(w, ZERO, seg0.torque)
        terms = laws.root_terms_with_magnitudes(res, lam)
        for k in START_KEYS:
            v, m = terms[k]
            if abs(std[k] - v) > COEFF_REL * m:
                ref.refuse("start", "%s: start.%s other than the root at the declared start state" % (where, k))
    # max_state: each root term's maximum, recomputed at its state m under its segment's controls.
    nP, accP = _vals(rw, "n_P")
    idx = rw.tindex
    for k in ROOT_TERMS:
        m, si = msd[k]
        if not (0 <= si < len(w.segments)):
            ref.refuse("max_state_range", "%s: max_state.%s names no segment" % (where, k))
            continue
        seg = w.segments[si]
        if seg.lock == 1:
            ref.refuse("max_state_lock", "%s: max_state.%s names a segment inside the lock" % (where, k))
            continue
        ia, ib = idx.get(seg.start), idx.get(seg.end)
        if ia is None or ib is None:
            ref.flag("%s: segment %d's ends are not outputs; max_state.%s's range not formed" % (where, si, k))
        else:
            ma = w.nP0 - nP[ia]
            mb = w.nP0 - nP[ib]
            tol = accP[ia] + accP[ib] + unit40(nP[ia]) + unit40(nP[ib]) + unit40(m)
            if not (min(ma, mb) - tol <= m <= max(ma, mb) + tol):
                ref.refuse("max_state_range", "%s: max_state.%s's m lies outside its segment's range" % (where, k))
                continue
        res = laws.root_pools(w, m, seg.torque)
        terms = laws.root_terms_with_magnitudes(res, lam)
        v, mag = terms[k]
        if abs(mxd[k] - v) > COEFF_REL * mag:
            ref.refuse("max_state_term", "%s: max.%s other than the root gives at its max_state" % (where, k))
    # The lower bound: no term of max below a value the file gives outside the lock.
    for k in START_KEYS:
        if mxd[k] < std[k] - (unit40(std[k]) + unit40(mxd[k])):
            ref.refuse("max_lower", "%s: max.%s below start's" % (where, k))
    om, accO = _vals(rw, "omega")
    Th = w.Theta
    for i, (tf, _) in enumerate(w.outputs):
        if w.locked_at(tf):
            continue
        tau = w.torque_at(tf)
        uo = accO[i] + unit40(om[i])
        jv = abs(om[i]) / Th
        if mxd["j_star"] < jv - (uo / Th + unit40(mxd["j_star"])):
            ref.refuse("max_lower", "%s: max.j_star below |omega|/Theta at t=%s" % (where, float(tf)))
        wv = Th * abs(w.gamma * om[i] - tau) / w.kBT
        if mxd["w"] < wv - (Th * w.gamma * uo / w.kBT + unit40(mxd["w"])):
            ref.refuse("max_lower", "%s: max.w below |w*| at t=%s" % (where, float(tf)))
    # m's total variation, from n_P at the segments' ends.
    tv = ZERO
    tol = unit40(mxd["m_variation"])
    ok = True
    for seg in w.segments:
        ia, ib = idx.get(seg.start), idx.get(seg.end)
        if ia is None or ib is None:
            ok = False
            break
        tv += abs(nP[ib] - nP[ia])
        tol += accP[ia] + accP[ib] + unit40(nP[ia]) + unit40(nP[ib])
    if ok:
        if abs(mxd["m_variation"] - tv) > tol:
            ref.refuse("m_variation", "%s: m_variation other than its recomputation from n_P" % where)
    else:
        ref.flag("%s: a segment's end is not an output; m_variation not recomputed" % where)


def _check_register(ref, doc, w):
    rg = _need(doc["register"], w.name, "register")
    out = {}
    for k in REG_KEYS:
        v = _need(rg, k, "register[%s]" % w.name)
        if k in ("forward", "reverse", "net"):
            out[k] = {mk: _dec(ref, _need(v, mk, "register[%s].%s" % (w.name, k)), "register[%s].%s.%s"
                                % (w.name, k, mk)) for mk in MOM_KEYS}
        else:
            out[k] = _dec(ref, v, "register[%s].%s" % (w.name, k))
    ref.register[w.name] = out
    # Recorded, not refused: CRITERIA.md section 4 lists no recomputation of the register block.
    T = w.end
    kp = w.k0 * (w.sigma * w.A - w.lam * w.w).exp() * fdec(T)
    km = w.k0 * (-(ONE - w.sigma) * w.A + (ONE - w.lam) * w.w).exp() * fdec(T)
    exp = {"mu_plus": kp, "mu_minus": km, "affinity": w.affinity}
    for k, v in exp.items():
        if abs(out[k] - v) > COEFF_REL * abs(v) + Decimal("1e-60"):
            ref.flag("register[%s].%s departs from LAWS.md section 8 (recorded)" % (w.name, k))


# ---------------------------------------------------------------- checks, plants, reported, planted

def required_checks(worlds):
    names = {"8", "11"}
    for w in worlds:
        if w.arm == 3:
            names |= {"%d %s" % (n, w.name) for n in (1, 2, 3, 9, 10)}
            if w.is_stall():
                names.add("7 %s" % w.name)
        elif w.arm == 4:
            names |= {"%d %s" % (n, w.name) for n in (4, 9, 10, 12)}
        elif w.arm == 5:
            nums = (1, 2, 3, 9, 10) if w.turned else (5, 10)
            names |= {"%d %s" % (n, w.name) for n in nums}
        elif w.arm == 6:
            names.add("6 %s" % w.name)
    return names


def _check_checks(ref, doc, worlds):
    checks = doc["checks"]
    if not isinstance(checks, list):
        raise Refused(("missing_key", "checks is not a list"))
    seen = {}
    for c in checks:
        name = _need(c, "name", "checks[]")
        res = _dec(ref, _need(c, "residual", "checks[%s]" % name), "checks[%s].residual" % name)
        bnd = _dec(ref, _need(c, "bound", "checks[%s]" % name), "checks[%s].bound" % name)
        passes = _need(c, "passes", "checks[%s]" % name)
        num = str(name).split(" ", 1)[0]
        holds = (res >= bnd) if num in CHECKS_GE else (abs(res) <= bnd)
        if passes is not holds:
            ref.refuse("check_passes", "check %s: passes disagrees with its residual and bound" % name)
        elif not holds:
            ref.refuse("check_fails", "check %s fails" % name)
        seen[name] = c
    ref.checks = checks
    for name in sorted(required_checks(worlds)):
        if name not in seen:
            ref.refuse("check_missing", "lacks check %s" % name)


def _row_step_matches(row_step, want):
    if want == "triple":
        return True
    if want is None:
        return row_step is None
    return is_number(row_step) and float(row_step) == float(want)


def _check_plants(ref, doc, registry, arm, mode, places=None):
    rows = doc["plants"]
    if not isinstance(rows, list):
        raise Refused(("missing_key", "plants is not a list"))
    parsed = []
    for r in rows:
        for k in PLANT_ROW_KEYS:
            _need(r, k, "plants[]")
        parsed.append(r)
    ref.plants = parsed
    expected = plantdefs.expected_rows(registry, arm, mode, parsed, places)
    for e in expected:
        hits = [r for r in parsed if r["plant"] == e["plant"] and r["world"] == e["world"]
                and _row_step_matches(r["step_s"], e["step"])
                and (e["series"] is None or r["series"] == e["series"])]
        if not hits:
            ref.refuse("plant_place_missing", "lacks the plant row %s %s %s %s"
                       % (e["plant"], e["world"], e["step"], e["series"]))
            continue
        for r in hits:
            if r["check"] != e["check"]:
                ref.flag("plant row %s %s %s: check %s, expected %s" % (r["plant"], r["world"], r["series"],
                                                                    r["check"], e["check"]))
            if r["class"] != e["cls"]:
                ref.flag("plant row %s %s %s: class %s, expected %s" % (r["plant"], r["world"], r["series"],
                                                                    r["class"], e["cls"]))
    for r in parsed:
        where = "plant row %s %s %s" % (r.get("plant"), r.get("world"), r.get("series"))
        dist = _dec(ref, r["distance"], where + " distance")
        et = _dec(ref, r["expected_tolerance"], where + " expected_tolerance")
        is_e = r["class"] == "E" or plantdefs.row_is_e(r["plant"])
        if is_e:
            ec = r["expected_count"]
            if dist == 0:
                ref.refuse("plant_e_zero", "%s: an E row with a zero distance" % where)
            # Reading 2, item 9: a decimal string (an expectation for a stochastic row, item 7); at least one.
            from .dec import is_decimal_string
            if not (is_decimal_string(ec) and Decimal(ec) >= 1):
                ref.refuse("plant_e_zero", "%s: an E row's expected_count is not a decimal string of at least one"
                           % where)
            if et != 0 or r["margin"] is not None or r["no_margin"] is not True:
                ref.flag("%s: an E row holds expected_tolerance 0, margin null and no_margin true" % where)
            continue
        if et <= 0:
            ref.refuse("plant_margin", "%s: a non-positive expected tolerance" % where)
            continue
        mr = dist / et
        if mr < 10:
            ref.refuse("plant_margin", "%s: margin %s below 10" % (where, format(mr, ".4e")))
        mp = r["margin"]
        if mp is not None:
            mpd = _dec(ref, mp, where + " margin")
            if abs(mpd - mr) > abs(mr) * Decimal("1e-30") + unit40(mpd):
                ref.flag("%s: the published margin departs from distance/expected_tolerance" % where)
        if r["plant"] == "P21" or r["class"] == "Z":
            if et != 6:
                ref.flag("%s: a Z row's expected_tolerance is 6" % where)
        if r["plant"] == "P14":
            po = r["planted_order"]
            if po is None:
                ref.refuse("plant_order", "%s: P14's row lacks its planted_order" % where)
            elif _dec(ref, po, where + " planted_order") > Decimal("1.25"):
                ref.refuse("plant_order", "%s: P14's planted order above 1.25" % where)


def _check_reported(ref, doc, registry, arm):
    rep = doc["plants_reported"]
    if not isinstance(rep, list):
        raise Refused(("missing_key", "plants_reported is not a list"))
    parsed = []
    for e in rep:
        for k in REPORTED_KEYS:
            _need(e, k, "plants_reported[]")
        times = e["times_s"]
        n = len(times) if isinstance(times, list) else -1
        if n < 0 or not all(is_number(t) for t in times):
            raise Refused(("missing_key", "plants_reported %s %s: times_s" % (e["plant"], e["ledger"])))
        lists = {}
        for k in ("residual", "scale", "truncation"):
            v = e[k]
            if not (isinstance(v, list) and len(v) == n):
                raise Refused(("missing_key", "plants_reported %s %s: %s" % (e["plant"], e["ledger"], k)))
            lists[k] = [_dec(ref, x, "plants_reported %s %s" % (e["plant"], k)) for x in v]
        parsed.append({"plant": e["plant"], "run": e["run"], "ledger": e["ledger"],
                       "times": [float(t) for t in times], "residual": lists["residual"],
                       "scale": lists["scale"], "truncation": lists["truncation"]})
    ref.plants_reported = parsed
    for run in registry.plant_runs():
        if arm != 0 and run.arm != arm:
            continue
        for role in plantdefs.PLANTS[run.plant]["stop_roles"]:
            names = plantdefs.role_names(role)
            hit = [e for e in parsed if e["plant"] == run.plant and e["run"] == run.name and e["ledger"] in names]
            if not hit:
                ref.refuse("missing_key", "plants_reported lacks %s %s (%s)" % (run.plant, run.name, role))
                continue
            have = sorted(hit[0]["times"])
            for tf in run.step_times():
                x = float(tf)
                k = bisect.bisect_left(have, x - TIME_EPS)
                if not (k < len(have) and abs(have[k] - x) <= TIME_EPS):
                    ref.refuse("missing_key", "plants_reported %s %s (%s) lacks the step time %s"
                               % (run.plant, run.name, role, float(tf)))
                    break


def _check_planted_series(ref, doc, registry, arm, mode, places=None):
    ps = doc["planted_series"]
    if not isinstance(ps, dict):
        raise Refused(("missing_key", "planted_series is not an object"))
    ref.planted_series = ps
    for pid, world, h, series in plantdefs.expected_planted(registry, arm, mode, ref.plants, places):
        d = ref.planted(pid, world, h)
        if d is None:
            ref.refuse("missing_key", "planted_series lacks %s %s|%s" % (pid, world, float(h) if h else h))
            continue
        for s in series:
            sd = d.get(s)
            if not (isinstance(sd, dict) and isinstance(sd.get("times_s"), list) and isinstance(sd.get("value"), list)
                    and len(sd["times_s"]) == len(sd["value"])):
                ref.refuse("missing_key", "planted_series %s %s|%s lacks %s" % (pid, world, h, s))
                continue
            for v in sd["value"]:
                _dec(ref, v, "planted_series %s %s %s" % (pid, world, s))
