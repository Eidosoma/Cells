"""Fabricated sets for the judge's self-tests (CRITERIA.md section 6.4).

The judge's own invented worlds (prefix `jt-`, none of the registered numbers), a reference of them that passes
C0, honest tables, plant runs and the notes. The arm 4 reference rests on a fabricated monotone trajectory m(t)
(not the motion's solution: C0 does not judge the physics of a trajectory), from which every series follows
by LAWS.md section 6's maps, so that the run's own identities hold. Nothing here is a reference value of a
registered world. The register set of T10 takes the registered arm 6 inputs, with a register block the judge
forms itself from LAWS.md section 8's closed forms.
"""

import copy
import hashlib
import json
import math
import os
import random
from decimal import Decimal, ROUND_CEILING
from fractions import Fraction

from . import jsonio
from . import laws
from . import reference as REF
from .dec import D, ZERO, ONE, TWO_PI, fdec, frac
from .registry import Registry, Lit, HOLDS

T_K = 300.0
REVISION = "a" * 40
BUILD = "b" * 40
X2_ID = "cells.execution.step_doubled_energy@1"
CONST_NAME = "ENGINE-CONSTANTS-2026-11-29.json"
# Two grids: the dyadic one of the base set, and a decimal one (steps 0.1, 0.025, ...), on which a row's double
# and a literal's fraction differ, as an invented file's may.
GRIDS = {
    "dyadic": {"out3": "0.125", "h3": ("0.125", "0.03125"), "out5": "0.0625", "h5": ("0.015625", "0.00390625"),
               "switch": ("0", "0.03125", "0.3125", "0.5", "0.75"), "lead": ("0", "0.125", "0.5"), "out4": "0.125",
               "h4": ("0.125", "0.0625", "0.03125"), "retry4": "0.015625"},
    "decimal": {"out3": "0.1", "h3": ("0.1", "0.025"), "out5": "0.1", "h5": ("0.02", "0.005"),
                "switch": ("0", "0.02", "0.3", "0.5", "0.74"), "lead": ("0", "0.2", "0.5"), "out4": "0.1",
                "h4": ("0.1", "0.05", "0.025"),
                "retry4": "0.0125"},
}
SWITCH = [float(x) for x in GRIDS["dyadic"]["switch"]]
RESTART_AT = 1.0
VARIANTS = {
    "P1": "the population's work on its rotor is not booked",
    "P2": "the load's work enters the affinity with its sign reversed",
    "P3": "a slip mode at a twentieth of the capacity, and the angle read from the population's ion transfer",
    "P4": "no load in the reverse rate",
    "P5": "the drag heat booked from the mean speed since t = 0",
    "P6": "a drag declared per Hz taken as per rad/s",
    "P7": "the reverse step's ion not moved",
    "P8": "the angle advanced per fmol of cycles, not per rotor",
    "P9": "the drag torque lagged one step",
}
def places_for(grid="dyadic"):
    """The self-tests' places of the record and mapping plants (in place of CRITERIA.md 6.1's)."""
    g = GRIDS[grid]
    return {
        "P10": [("jt-La", g["h3"][1])],
        "P11": [("jt-W", g["h4"][2])],
        "P12": [("jt-W", g["h4"][2])],
        "P13": [("jt-W", g["h4"][2])],
        "P14": [("jt-W", "triple")],
        "P15": [("jt-W", g["h4"][2])],
        "P16": [("jt-W", g["h4"][1])],
        "P17": [("jt-F", g["h5"][1])],
        "P18": [("jt-Ga", None)],
        "P19": [("jt-Ga", None)],
        "P20": [("jt-Ga", None)],
        "P21": [("jt-Ga", None), ("jt-Gb", None), ("jt-Gc", None)],
    }


PLACES = places_for("dyadic")


def grid(end, dt):
    """Output times from a decimal literal step: each the double of k x dt in decimal, so that a decimal grid's
    times are written as their literals (0.3, not 0.30000000000000004)."""
    dt = Decimal(dt if isinstance(dt, str) else repr(dt))
    n = int(Decimal(repr(end)) / dt)
    return [float(Decimal(k) * dt) for k in range(n + 1)]


def s40(d):
    d = D(d)
    if d == 0:
        return "0"
    return format(d, ".39e")


def acc_of(scale, value=0):
    """An accuracy at reading 2's floor, 5e-39 of max(scale, |value|), three digits rounded up."""
    a = max(D(scale), abs(D(value))) * Decimal("5e-39")
    if a == 0:
        return "0"
    q = Decimal(10) ** (a.adjusted() - 2)
    return format(a.quantize(q, rounding=ROUND_CEILING), "e")


def _held(cP, cN, kappa, lam, drag, per="rad_per_s", torque=None, end=0.5, dt="0.125", Nr=1, spt=4):
    return {"end_s": end, "execution": {"material_tolerance_fmol": 1e-11},
            "ion": {"held": True, "start_mM": {"N": cN, "P": cP}, "valence": 0, "volumes_pL": None},
            "lock": [[0.0, 0]], "membrane": None, "outputs_s": grid(end, dt),
            "population": {"capacity_fmol_s": kappa, "load_share": lam, "slip": None, "steps_per_turn": spt,
                           "voltage_share": 0.5},
            "rotor": {"count": Nr, "drag": {"per": per, "value": drag}, "turned": True}, "temperature_K": T_K,
            "torque_pN_nm": torque or [[0.0, 0.0]]}


def _stall_torque(cP, cN, spt):
    T = D(T_K)
    kBT = laws.kBT_of(T)
    x = (D(cN) / D(cP)).ln()
    return float(x * kBT / (TWO_PI / spt))


def invented_inputs(grid_name="dyadic"):
    g = GRIDS[grid_name]
    sw = [float(x) for x in g["switch"]]
    o3, o5, o4 = g["out3"], g["out5"], g["out4"]
    W = {}
    W["jt-La"] = _held(30.0, 0.6, 2e-08, 0.5, 0.001953125, dt=o3)
    W["jt-Lz"] = _held(30.0, 0.6, 2e-08, 0.0, 0.001953125, dt=o3)
    W["jt-L1"] = _held(30.0, 0.6, 2e-08, 1.0, 0.001953125, dt=o3)
    W["jt-Z"] = _held(30.0, 0.6, 1e-08, 0.5, 0.0, torque=[[0.0, -3.0]], dt=o3)
    W["jt-S"] = _held(30.0, 0.6, 1e-08, 0.5, 0.00390625, torque=[[0.0, _stall_torque(30.0, 0.6, 4)]], dt=o3)
    W["jt-H"] = _held(30.0, 0.6, 1e-08, 0.5, 0.03, per="Hz", dt=o3)
    W["jt-C"] = _held(30.0, 0.6, 1e-08, 0.5, 0.00390625, end=1.0, dt=o5,
                      torque=[[t, l] for t, l in zip(sw, [-1.0, -3.0, -1.0, -3.0, -1.0])])
    for name, per, drag, levels in (("jt-F", "Hz", 25.0, [0.0, 4.0, 0.0, 4.0, 0.0]),
                                    ("jt-R", "rad_per_s", 3.0, [2.0, -2.0, 2.0, -2.0, 2.0])):
        W[name] = {"end_s": 1.0, "execution": {"material_tolerance_fmol": 1e-11}, "ion": None,
                   "lock": [[0.0, 0]], "membrane": None, "outputs_s": grid(1.0, o5), "population": None,
                   "rotor": {"count": 1, "drag": {"per": per, "value": drag}, "turned": False},
                   "temperature_K": T_K, "torque_pN_nm": [[t, l] for t, l in zip(sw, levels)]}
    # A free rotor whose leading zero-torque segment holds outputs after 0: theta, drag_heat and external_work
    # are structural zeros there, class E by reading 1, item 2 (132d194f).
    W["jt-Fz"] = {"end_s": 1.0, "execution": {"material_tolerance_fmol": 1e-11}, "ion": None,
                  "lock": [[0.0, 0]], "membrane": None, "outputs_s": grid(1.0, o5), "population": None,
                  "rotor": {"count": 1, "drag": {"per": "rad_per_s", "value": 2.0}, "turned": False},
                  "temperature_K": T_K,
                  "torque_pN_nm": [[float(t), l] for t, l in zip(g["lead"], [0.0, 5.0, 0.0])]}
    for name, VP, cP, VN, cN, V0, lam, zeta, torque, lock in (
            ("jt-W", 0.05, 25.0, 0.002, 0.5, 30.0, 0.5, 0.5, [[0.0, 0.0], [1.0, -12.0], [2.0, -40.0], [2.5, -12.0]],
             [[0.0, 0], [2.0, 1], [2.5, 0]]),
            ("jt-V", 0.002, 0.5, 0.05, 25.0, -30.0, 0.0, 1.0, [[0.0, 0.0]], [[0.0, 0]])):
        outs = grid(4.0, o4)
        W[name] = {"compare_s": outs[1:], "end_s": 4.0, "execution": {"material_tolerance_fmol": 1e-11},
                   "ion": {"held": False, "start_mM": {"N": cN, "P": cP}, "valence": 1,
                           "volumes_pL": {"N": VN, "P": VP}},
                   "lock": lock, "membrane": {"capacitance_pF": 0.3, "start_voltage_mV": V0}, "outputs_s": outs,
                   "population": {"capacity_fmol_s": 6e-06, "load_share": lam, "slip": None, "steps_per_turn": 10,
                                  "voltage_share": zeta},
                   "rotor": {"count": 128, "drag": {"per": "rad_per_s", "value": 0.25}, "turned": True},
                   "temperature_K": T_K, "torque_pN_nm": torque}
    for name, w in (("jt-Ga", 1.0), ("jt-Gb", 3.0), ("jt-Gc", 5.0)):
        W[name] = {"end_s": 6.0, "register": {"drive_kBT": 3.0, "drive_share": 0.5, "lanes": 96, "load_kBT": w,
                                              "load_share": 0.5, "rate_per_s": 4.0, "states": 3},
                   "temperature_K": T_K}
    runs = []

    def run(name, arm, world, step=None, role="judged", plant=None, variant=None, seed=None, x2=True):
        runs.append({"arm": arm, "energy_check": {"cap": 0.002} if (x2 and arm != 6 and role != "plant") else None,
                     "expects": None, "name": name, "plant": plant, "role": role, "seed": seed,
                     "step": {"s": step} if step is not None else None, "variant": variant, "world": world})

    h3 = [float(x) for x in g["h3"]]
    h4 = [float(x) for x in g["h4"]]
    h5 = [float(x) for x in g["h5"]]
    for w in ("jt-La", "jt-Lz", "jt-L1"):
        for h in h3:
            run("%s h=%r" % (w, h), 3, w, h)
    for w in ("jt-Z", "jt-S", "jt-H"):
        run("%s h=%r" % (w, h3[0]), 3, w, h3[0])
    for w in ("jt-W", "jt-V"):
        for h in h4:
            run("%s h=%r" % (w, h), 4, w, h)
    run("jt-W h=%r restart" % h4[1], 4, "jt-W", h4[1], role="support", variant="restart at %r s" % RESTART_AT)
    for w in ("jt-F", "jt-R", "jt-C", "jt-Fz"):
        for h in h5:
            run("%s h=%r" % (w, h), 5, w, h)
    for i, w in enumerate(("jt-Ga", "jt-Gb", "jt-Gc")):
        run(w, 6, w, seed=101 + i)
    for pid, arm, w, h in (("P1", 3, "jt-Lz", h3[1]), ("P2", 3, "jt-Z", h3[0]), ("P3", 3, "jt-S", h3[0]),
                           ("P4", 3, "jt-La", h3[1]), ("P6", 3, "jt-H", h3[0]), ("P8", 3, "jt-L1", h3[1]),
                           ("P9", 3, "jt-Lz", h3[1]), ("P7", 4, "jt-W", h4[2]), ("P4", 5, "jt-C", h5[1]),
                           ("P5", 5, "jt-F", h5[1]), ("P6", 5, "jt-F", h5[1])):
        run("%s %s h=%r" % (pid, w, h), arm, w, h, role="plant", plant=pid, variant=VARIANTS[pid])
    return {"retry": {"arm4_step_s": float(g["retry4"]), "arm6_seeds": {"jt-Ga": 201, "jt-Gb": 202, "jt-Gc": 203}},
            "runs": runs, "schedule_rule": "the judge's self-test set", "schema": "rotary-load inputs, version 1",
            "worlds": W}


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = json.dumps(obj, sort_keys=True, indent=1).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(data)
    return data


# ---------------------------------------------------------------- the reference

def _held_world_ref(w):
    """Series, scales and cases of a world of arms 3 and 5, in decimal."""
    segs = []
    rates = []
    for ts in w.torque_segments:
        tau = D(ts.torque)
        if w.turned:
            q = laws.root_held(w, tau)
            q["torque"] = tau
        else:
            q = {"omega": tau / w.gamma, "torque": tau}
        segs.append(q)
        rates.append(laws.segment_rates(w, q, tau))
    series = {}
    for s in w.series:
        cls, val, acc, sca = [], [], [], []
        for tf, _ in w.outputs:
            c = w.entry_class(s, tf)
            if s == "omega":
                k = w.segment_at(tf, merged=False).index
                v = segs[k]["omega"] if c != "E" else ZERO
                sc = abs(v)
            else:
                v = ZERO
                sc = ZERO
                for k, ts in enumerate(w.torque_segments):
                    ov = fdec(ts.overlap(tf))
                    v += rates[k][s] * ov
                    sc += abs(rates[k][s]) * ov
            if c == "E":
                v = sc = ZERO
            cls.append(c)
            val.append(s40(v))
            sca.append(s40(sc))
            acc.append("0" if c == "E" else acc_of(sc, v))
        series[s] = {"class": cls, "value": val, "accuracy": acc, "scale": sca}
    case_segs = []
    for q, ts in zip(segs, w.torque_segments):
        sd = {"from_s": float(ts.start), "to_s": float(ts.end)}
        if w.turned:
            ebar = laws.e_bar(abs(q["j_free"]) * q["f_prime"], abs(q["j_star"]), q["j_plus"], q["j_minus"])
            for k in ("j_star", "j_free", "j_plus", "j_minus", "f_prime", "omega", "w", "X"):
                sd[k] = s40(q[k])
            sd["e_bar"] = s40(ebar)
            sd["rate_error"] = {}
            for s in w.series:
                (a, bp, bm), _ = laws.rate_error_coefficients(s, w, q, q["torque"], ebar)
                sd["rate_error"][s] = {"alpha": s40(a), "beta_plus": s40(bp), "beta_minus": s40(bm)}
        else:
            for k in REF.ROOT_KEYS:
                sd[k] = None
            sd["omega"] = s40(q["omega"])
            sd["rate_error"] = None
        case_segs.append(sd)
    return ({"times_s": [t for _, t in w.outputs], "series": series},
            {"segments": case_segs, "max": None, "max_state": None, "start": None})


def m_path(w, tf, c=ZERO):
    """The fabricated monotone trajectory m(t) (fmol), scaled by (1 + c) for an honest run's step."""
    t = fdec(tf)
    m = ZERO
    if w.name == "jt-V":
        amp = [Decimal("-3e-5")]
    else:
        amp = [Decimal("4e-5"), Decimal("-2e-5"), ZERO, Decimal("-1e-5")]
    for k, seg in enumerate(w.segments):
        a = amp[k] if k < len(amp) else ZERO
        if seg.start >= tf:
            break
        dt = fdec(min(tf, seg.end) - seg.start)
        m += a * (ONE - (-dt / Decimal("0.4")).exp())
    return m * (ONE + c)


def pool_series_at(w, tf, c=ZERO):
    """Every series of the fabricated arm 4 trajectory at t, in decimal."""
    m = m_path(w, tf, c)
    st = laws.pool_state(w, m)
    out = {"n_P": st["n_P"], "n_N": st["n_N"], "V_PN": st["V_PN"],
           "theta": w.Theta * (laws.N_F / D(w.N_r)) * m}
    seg = w.segment_at(tf)
    if seg.lock == 1:
        out["omega"] = ZERO
    else:
        out["omega"] = laws.root_pools(w, m, seg.torque)["omega"]
    # The total variation of m to t, along the segments (m is monotone on each).
    tv = ZERO
    for s in w.segments:
        if s.start >= tf:
            break
        tv += abs(m_path(w, min(tf, s.end), c) - m_path(w, s.start, c))
    t1 = w.first_nonzero_torque()
    tv1 = ZERO
    if t1 is not None:
        for s in w.segments:
            if s.start >= min(tf, t1):
                break
            tv1 += abs(m_path(w, min(tf, t1, s.end), c) - m_path(w, s.start, c))
    D_ = Decimal("2e-3") * tv
    Wx = Decimal("-5e-4") * (tv - tv1) if (t1 is not None and tf > t1) else ZERO
    out["drag_heat"] = D_
    out["external_work"] = Wx
    out["population_work"] = D_ - Wx
    out["kinetic_heat"] = Decimal("3e-3") * tv
    out["forward"] = Decimal("7") * tv
    out["reverse"] = Decimal("2") * tv
    return out


def _pool_world_ref(w):
    vals = {tf: pool_series_at(w, tf) for tf, _ in w.outputs}
    series = {}
    idx = {tf: i for i, (tf, _) in enumerate(w.outputs)}
    for s in w.series:
        cls, val, acc, sca = [], [], [], []
        for tf, _ in w.outputs:
            c = w.entry_class(s, tf)
            v = vals[tf][s]
            if c == "E":
                v = ZERO
                sc = ZERO
            elif tf == 0 or s == "omega":
                sc = abs(v)
            elif s in ("n_P", "n_N"):
                sc = max(abs(vals[t2][s]) for t2, _ in w.outputs if t2 <= tf)
            else:
                sc = ZERO
                for seg in w.segments:
                    if seg.start >= tf:
                        break
                    sc += abs(vals[min(tf, seg.end)][s] - vals[seg.start][s])
            cls.append(c)
            val.append(s40(v))
            sca.append(s40(sc))
            acc.append("0" if c == "E" else acc_of(sc, v))
        series[s] = {"class": cls, "value": val, "accuracy": acc, "scale": sca}
    # start, max, max_state, m_variation
    lam = w.lam
    res0 = laws.root_pools(w, ZERO, w.segments[0].torque)
    t0 = laws.root_terms_with_magnitudes(res0, lam)
    start = {k: s40(t0[k][0]) for k in REF.START_KEYS}
    best = {k: (None, None, None) for k in REF.ROOT_TERMS}
    for tf, _ in w.outputs:
        seg = w.segment_at(tf)
        if seg.lock == 1:
            continue
        m = m_path(w, tf)
        res = laws.root_pools(w, m, seg.torque)
        terms = laws.root_terms_with_magnitudes(res, lam)
        for k in REF.ROOT_TERMS:
            v = terms[k][0]
            if best[k][0] is None or v > best[k][0]:
                best[k] = (v, m, seg.index)
    mx = {k: s40(best[k][0]) for k in REF.ROOT_TERMS}
    mv = ZERO
    for seg in w.segments:
        mv += abs(vals[seg.end]["n_P"] - vals[seg.start]["n_P"])
    mx["m_variation"] = s40(mv)
    ms = {k: {"m": s40(best[k][1]), "segment": best[k][2]} for k in REF.ROOT_TERMS}
    return ({"times_s": [t for _, t in w.outputs], "series": series},
            {"segments": None, "max": mx, "max_state": ms, "start": start})


def register_block(w):
    T = fdec(w.end)
    kp = w.k0 * (w.sigma * w.A - w.lam * w.w).exp()
    km = w.k0 * (-(ONE - w.sigma) * w.A + (ONE - w.lam) * w.w).exp()
    mp, mm = kp * T, km * T
    se = (ONE / (D(w.M) * mp) + ONE / (D(w.M) * mm)).sqrt()
    mom = lambda m: {"mean": s40(m), "var": s40(m), "mu4": s40(m + 3 * m * m)}
    tot = mp + mm
    return {"mu_plus": s40(mp), "mu_minus": s40(mm), "affinity": s40(w.affinity), "forward": mom(mp),
            "reverse": mom(mm), "net": {"mean": s40(mp - mm), "var": s40(tot), "mu4": s40(tot + 3 * tot * tot)},
            "ratio_se": s40(se)}


def register_ref_dict(w):
    """The register block as the judge reads it (Decimals), from LAWS.md section 8."""
    b = register_block(w)
    out = {}
    for k, v in b.items():
        out[k] = {mk: D(mv) for mk, mv in v.items()} if isinstance(v, dict) else D(v)
    return out


def make_reference(reg, arm=0, places=PLACES):
    worlds = [w for w in reg.worlds.values() if arm == 0 or w.arm == arm]
    doc = {"kind": REF.KIND, "arm": arm, "inputs_sha256": reg.sha256,
           "constants": dict(laws.CONSTANT_LITERALS), "worlds": {}, "cases": {}, "register": {}, "plants": [],
           "plants_reported": [], "planted_series": {}, "checks": [], "reported": [],
           "provenance": {"revision": REVISION, "sha256_of_this_file_excluded": True}}
    for w in worlds:
        if w.is_register:
            doc["register"][w.name] = register_block(w)
        elif w.arm == 4:
            doc["worlds"][w.name], doc["cases"][w.name] = _pool_world_ref(w)
        else:
            doc["worlds"][w.name], doc["cases"][w.name] = _held_world_ref(w)
    for name in sorted(REF.required_checks(worlds)):
        num = name.split(" ")[0]
        if num == "11":
            doc["checks"].append({"name": name, "residual": "100", "bound": "10", "passes": True})
        elif num == "12":
            doc["checks"].append({"name": name, "residual": "0.9", "bound": "0.5", "passes": True})
        else:
            doc["checks"].append({"name": name, "residual": "0", "bound": "1e-30", "passes": True})
    from .plantdefs import expected_rows, expected_planted
    rows = []
    for e in expected_rows(reg, arm, "registered", [], places):
        cls = e["cls"]
        st = e["step"]
        step_s = None if st is None else (float(reg.triple(reg.worlds[e["world"]])[-1].h) if st == "triple"
                                          else float(st))
        row = {"plant": e["plant"], "check": e["check"], "series": e["series"] or "ratio", "class": cls,
               "world": e["world"], "step_s": step_s, "time_s": 0.5, "honest": "1", "planted": "2",
               "distance": "1000", "expected_tolerance": "1", "margin": "1000", "no_margin": False,
               "expected_count": None, "planted_order": None}
        if cls == "E":
            row.update(distance="1", expected_tolerance="0", margin=None, no_margin=True, expected_count="1")
        if cls == "Z":
            row.update(distance="100", expected_tolerance="6", margin=s40(Decimal(100) / 6))
        if e["plant"] == "P14":
            row["planted_order"] = "1.0"
        rows.append(row)
    doc["plants"] = rows
    from .plantdefs import PLANTS
    for run in reg.plant_runs():
        if arm != 0 and run.arm != arm:
            continue
        for role in PLANTS[run.plant]["stop_roles"]:
            times = [float(t) for t in run.step_times()]
            doc["plants_reported"].append({
                "plant": run.plant, "run": run.name, "ledger": role, "times_s": times,
                "residual": [s40(Decimal("1e-3") * D(t)) for t in times],
                "scale": [s40(D(t)) for t in times],
                "truncation": [s40(Decimal("1e-9")) if run.arm == 4 else "0" for _ in times]})
    for pid, wname, h, series in expected_planted(reg, arm, "registered", rows, places):
        w = reg.worlds[wname]
        key = "%s|%r" % (wname, float(h))
        dd = doc["planted_series"].setdefault(pid, {}).setdefault(key, {})
        for s in series:
            if pid == "P14":
                hd = fdec(h)
                times, vals = [], []
                for tf, t in w.outputs:
                    y = pool_series_at(w, tf)[s]
                    times.append(t)
                    vals.append(s40(y * (ONE + 2 * hd)))
                dd[s] = {"times_s": times, "value": vals}
            else:
                dd[s] = {"times_s": [t for _, t in w.outputs], "value": ["1" for _ in w.outputs]}
    return doc


# ---------------------------------------------------------------- the notes

def strings_note(reg, revision=REVISION, constants_sha=None, ledgers=None):
    runs = {}
    for name, r in reg.runs.items():
        if r.arm == 6:
            runs[name] = {"model": "cells.model.assembly_lineages@2", "solver": "exact-events",
                          "kinds": [], "laws": ["cells.reaction.stochastic_mass_action@1"], "operators": []}
        else:
            runs[name] = {"model": "cells.model.resolved_pump_tissue@3",
                          "solver": "cells.solver.imex_ars222_face_electromigration@1",
                          "kinds": ["cells.kind.transporter@1"] if r.world.turned else [],
                          "laws": ["cells.cycle.ion_rotary_step@1"] if r.world.turned else [], "operators": []}
    from .notes import FLOOR_LEDGERS
    return {"kind": "rotary-load registered strings, version 1", "revision": revision,
            "ids": {"model": "cells.model.resolved_pump_tissue@3", "inner_model": "", "solver": "s", "kind": "k",
                    "law": "l", "x2": X2_ID, "register_model": "r", "register_reaction": "q"},
            "runs": runs, "ledgers": dict(ledgers or FLOOR_LEDGERS),
            "roles": {"rotor_energy": "rotor_energy", "rotor_turns": "rotor_turns", "energy": "energy",
                      "material": "local"},
            "constants_note": CONST_NAME, "constants_sha256": constants_sha or "0" * 64}


def constants_note(L=60, cp=16.0, cm=16.0, amax=200.0):
    return {"kind": "rotary-load engine constants, version 1", "build_revision": BUILD, "bracket_halvings": L,
            "c_forward": cp, "c_reverse": cm, "argument_bound": amax}


# ---------------------------------------------------------------- tables

def poisson(rng, mu):
    """An exact Poisson draw: a sum of Knuth draws of means below 30."""
    mu = float(mu)
    n = max(1, int(math.ceil(mu / 25.0)))
    part = mu / n
    L = math.exp(-part)
    tot = 0
    for _ in range(n):
        k, p = 0, 1.0
        while True:
            p *= rng.random()
            if p <= L:
                break
            k += 1
        tot += k
    return tot


def register_lanes(w, seed, mu_plus=None, mu_minus=None):
    rng = random.Random(seed)
    blk = register_ref_dict(w)
    mp = mu_plus if mu_plus is not None else blk["mu_plus"]
    mm = mu_minus if mu_minus is not None else blk["mu_minus"]
    f = [poisson(rng, mp) for _ in range(w.M)]
    r = [poisson(rng, mm) for _ in range(w.M)]
    return lanes_from_counts(w, f, r)


def lanes_from_counts(w, f, r):
    nu = [a - b for a, b in zip(f, r)]
    start = [l % w.states for l in range(w.M)]
    aff = float(w.affinity)
    return {"start": start, "final": [(s + n) % w.states for s, n in zip(start, nu)], "forward": list(f),
            "reverse": list(r), "supplied_drive_hi": list(nu), "supplied_load_lo": list(nu),
            "supplied_drive_lo": [-n for n in nu], "supplied_load_hi": [-n for n in nu],
            "reservoir_work": [aff * n for n in nu], "heat": [aff * n for n in nu]}


def source():
    return {"engine_revision": REVISION, "checkout_dirty": False, "snapshot": "snapshot-jt",
            "snapshot_patch_sha256": jsonio.EMPTY_SHA256, "python": "3", "numpy": "n", "scipy": "s", "jax": "j",
            "blas_threads": 1, "machine": "m"}


def echo(run):
    e = copy.deepcopy(run.world.echo_block())
    e = json.loads(json.dumps(e))
    e["step_s"] = float(run.step) if run.step is not None else None
    if run.plant == "P3":
        e["population"]["slip"] = {"capacity_fmol_s": float(D(e["population"]["capacity_fmol_s"]) / 20)}
    return e


class Fab:
    """The self-tests' base set: inputs, reference, notes and honest tables, written under a folder."""

    def __init__(self, root, ref_mutator=None, grid_name="dyadic"):
        self.root = root
        self.grid = grid_name
        self.places = places_for(grid_name)
        os.makedirs(root, exist_ok=True)
        self.inputs_doc = invented_inputs(grid_name)
        self.inputs_path = os.path.join(root, "inputs.json")
        write_json(self.inputs_path, self.inputs_doc)
        self.reg = Registry(self.inputs_path)
        self.spec = os.path.join(root, "spec")
        os.makedirs(self.spec, exist_ok=True)
        cbytes = write_json(os.path.join(self.spec, CONST_NAME), constants_note())
        self.const_sha = hashlib.sha256(cbytes).hexdigest()
        self.strings_doc = strings_note(self.reg, constants_sha=self.const_sha)
        self.strings_path = os.path.join(root, "strings.json")
        write_json(self.strings_path, self.strings_doc)
        self.ref_doc = make_reference(self.reg, places=self.places)
        if ref_mutator:
            ref_mutator(self.ref_doc)
        self.ref_path = os.path.join(root, "reference.json")
        write_json(self.ref_path, self.ref_doc)
        self.c_h = {}  # arm 4: the run's relative perturbation of m, by step

    def perturbation(self, run):
        if run.name in self.c_h:
            return self.c_h[run.name]
        return Decimal("0.5") * fdec(run.h) ** 2 if run.h is not None else ZERO

    def entry(self, run, status="completed", refusal=None, c=None):
        w = run.world
        e = {"status": status, "world": w.name, "variant": run.variant, "plant": run.plant,
             "ids": copy.deepcopy(self.strings_doc["runs"].get(run.name) or self.strings_doc["runs"][
                 self._world_run(run)]),
             "step_s": float(run.step) if run.step is not None else None, "steps": run.steps, "seed": run.seed,
             "execution": self._execution(run), "t": [], "series": {}, "lanes": {}, "inputs": echo(run),
             "definition": {"declared": True}, "checks": {"energy": {"residual": 0.0, "tolerance": 1e-8}},
             "restart": None, "host_patch": None, "refusal": refusal, "source": source(),
             "record": "records/%s.json" % run.name,
             "record_sha256": hashlib.sha256(run.name.encode()).hexdigest()}
        if run.restart_time is not None:
            e["restart"] = {"time_s": float(run.restart_time), "step_index": int(run.restart_time / run.h),
                            "through": "a checkpoint file loaded in a second process"}
        if run.role == "plant":
            e["host_patch"] = {"id": run.plant, "change": run.variant,
                               "sha256": hashlib.sha256(run.plant.encode()).hexdigest()}
        if w.is_register:
            e["t"] = [float(w.end)]
            e["lanes"] = register_lanes(w, run.seed)
            return e
        outs = run.outputs()
        e["t"] = [t for _, t in outs]
        e["series"] = self.series_values(run, outs, c)
        return e

    def _world_run(self, run):
        for n, r in self.reg.runs.items():
            if r.world is run.world and r.role == "judged":
                return n
        raise KeyError(run.name)

    def _execution(self, run):
        w = run.world
        if w.is_register:
            return {"energy_check": None, "material_tolerance_fmol": None}
        if run.role == "plant":
            return {"energy_check": None, "material_tolerance_fmol": 1e-11}
        return {"energy_check": {"id": X2_ID, "cap": 0.002, "other": {}}, "material_tolerance_fmol": 1e-11}

    def series_values(self, run, outs, c=None):
        w = run.world
        ref = self.ref_doc
        out = {s: [] for s in w.series}
        if w.arm == 4:
            c = self.perturbation(run) if c is None else D(c)
            for tf, _ in outs:
                v = pool_series_at(w, tf, c)
                for s in w.series:
                    cls = w.entry_class(s, tf)
                    out[s].append(0.0 if cls == "E" else float(v[s]))
            return out
        wd = ref["worlds"][w.name]
        idx = {float(t): i for i, t in enumerate(wd["times_s"])}
        for tf, _ in outs:
            i = idx[float(tf)]
            for s in w.series:
                out[s].append(float(Decimal(wd["series"][s]["value"][i])))
        return out


def table_doc(entries, arm, missing=()):
    from .tables import TABLE_KIND, UNITS
    return {"kind": TABLE_KIND, "arm": arm, "runs": entries, "missing": list(missing), "units": dict(UNITS)}


def write_records(folder, doc):
    """Each run's record file at records/<run name>.json, bound by its entry's record_sha256 (TABLE.md 1)."""
    rd = os.path.join(folder, "records")
    os.makedirs(rd, exist_ok=True)
    for name, e in doc.get("runs", {}).items():
        if not isinstance(e, dict):
            continue
        data = json.dumps({"run": name, "definition": e.get("definition")}, sort_keys=True).encode("utf-8")
        with open(os.path.join(rd, "%s.json" % name), "wb") as fh:
            fh.write(data)
        if e.get("record_sha256") == hashlib.sha256(name.encode()).hexdigest():
            e["record_sha256"] = hashlib.sha256(data).hexdigest()


def write_table(folder, filename, doc, sums=True, raw=None):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    if raw is None and isinstance(doc, dict):
        write_records(folder, doc)
    data = raw if raw is not None else json.dumps(doc, sort_keys=True).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(data)
    if sums:
        lines = []
        for fn in sorted(os.listdir(folder)):
            if fn.startswith("table_arm") and fn.endswith(".json"):
                with open(os.path.join(folder, fn), "rb") as fh:
                    lines.append("%s  %s\n" % (hashlib.sha256(fh.read()).hexdigest(), fn))
        with open(os.path.join(folder, "SHA256SUMS"), "w") as fh:
            fh.write("".join(lines))
    return path
