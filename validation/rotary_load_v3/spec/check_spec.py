"""Pure-Python specification consistency self-test for rotary-load-v3.

Verifies BEFORE any reference outputs or engine runs exist (D308, D453, D459, D460):
  1. Deterministic byte-for-byte reproducibility of worlds.json from draw_worlds.py.
  2. Strict schema, unique-key JSON parse, version-3 literals, ENGINE-CONSTANTS-2026-12-02.json
     structure/ceilings, 70-digit Decimal constant hygiene, and exact rational grid alignment.
  3. Strict distinctness of every v3 world, Arm 5 schedule, and Arm 6 seed/retry seed from BOTH
     frozen rotary-load-v1 and frozen rotary-load-v2 (tag rotary-load-v2-criteria-2026-12-01).
  4. All physical and post-D460 engine domain bounds (ARGUMENT_BOUND <= 60, normal binary64
     floor >= 2^-1022, r * e_bar <= 2^-20, stall |X*| <= 1e-14, counter-ion positivity,
     Arm 4 explicit step stability < 1, no heat halving >= 0.5, Arm 4 gap < 0.5, Arm 4
     class-S order resolution, and Arm 6 non-dyadic A - w).
  5. Quantitative planted-fault discrimination ratios (plant signal) / (expected honest
     tolerance at ceilings L_br=52, c+=c-=c_net=1024) >= 10 across ALL plants P1-P22.

Uses Python standard library ONLY. NEVER imports cells, NEVER runs the engine, and NEVER
writes any reference output files.

Usage:
  python3 validation/rotary_load_v3/spec/check_spec.py
"""

import json
import math
import re
import subprocess
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
REPO_ROOT = HERE.parents[2]
V1_INPUTS_PATH = REPO_ROOT / "validation" / "rotary_load" / "spec" / "inputs.json"
V2_CRITERIA_REF = "rotary-load-v2-criteria-2026-12-01:validation/rotary_load_v2/spec/worlds.json"
V3_WORLDS_PATH = HERE / "worlds.json"
CONSTANTS_PATH = PKG_ROOT / "ENGINE-CONSTANTS-2026-12-02.json"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import draw_worlds  # noqa: E402

# Exact SI defining constants (LAWS.md §0)
N_A = 6.02214076e23
K_B = 1.380649e-23
E_CHG = 1.602176634e-19
N_F = 602214076.0
F_CONST = N_A * E_CHG
R_CONST = N_A * K_B
CHARGE_PER_FMOL = F_CONST * 1e-15
U = 2.0**-53
PI = math.pi
NORMAL_FLOOR = 2.0**-1022
GAMMA_A = 1.0 - 1.0 / math.sqrt(2.0)
DELTA_ARS = 1.0 - 1.0 / (2.0 * GAMMA_A)

# Engine constants ceilings (CRITERIA.md §1) and post-D460 filed counts (LAWS.md §9)
L_BR_CEIL = 52
C_CEIL = 1024.0
K4_CEIL = 64.0 + 3.0 * C_CEIL  # 3136
K4_FILED = 64.0 + 906.0 + 966.0 + 973.0  # 2909
ARGUMENT_BOUND = 60.0
K_SMALL = 6.0
K_LARGE = 20.0
K_ACC = 32.0
K_OMEGA = 8.0
EXPLICIT_STEP_BOUND = 1.0
MARGIN_FLOOR = 10.0
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def _unique_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _read_unique_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_pairs)


def _loads_unique_json(text):
    return json.loads(text, object_pairs_hook=_unique_pairs)


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _kbt_pn_nm(T):
    return 1.380649e-2 * T


def _is_dyadic_exact(val):
    """Return True if float `val` is an exact dyadic rational k / 2^m with |m| <= 10."""
    frac = Fraction(val)
    d = frac.denominator
    return (d & (d - 1)) == 0 and d <= 1024


def _solve_root(bp, bm, lam, w0, r):
    oml = 1.0 - lam
    j_free = bp * math.exp(-lam * w0) - bm * math.exp(oml * w0)
    if r == 0.0 or j_free == 0.0:
        w = w0
        jp = bp * math.exp(-lam * w)
        jm = bm * math.exp(oml * w)
        return dict(j=j_free, j_free=j_free, jp=jp, jm=jm, fp=1.0 + r * (lam * jp + oml * jm), w=w)
    lo, hi = (0.0, j_free) if j_free > 0 else (j_free, 0.0)
    if bp > 0 and bm > 0:
        cap = abs(math.log(bm / bp) + w0) / r
        if abs(j_free) > cap:
            lo, hi = (0.0, cap) if j_free > 0 else (-cap, 0.0)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        w = w0 + r * mid
        jp = bp * math.exp(-lam * w)
        jm = bm * math.exp(oml * w)
        f = mid - (jp - jm)
        if f == 0.0 or abs(hi - lo) <= 1e-16 * max(1.0, abs(mid)):
            lo = hi = mid
            break
        if f > 0:
            hi = mid
        else:
            lo = mid
    j = 0.5 * (lo + hi)
    w = w0 + r * j
    jp = bp * math.exp(-lam * w)
    jm = bm * math.exp(oml * w)
    fp = 1.0 + r * (lam * jp + oml * jm)
    return dict(j=j, j_free=j_free, jp=jp, jm=jm, fp=fp, w=w)


def _e_j_ceil(q):
    return (2.0 ** (-L_BR_CEIL)) * abs(q["j_free"]) * q["fp"] + U * (
        4.0 * abs(q["j"])
        + (C_CEIL + 2.0) * q["jp"]
        + (C_CEIL + 2.0) * q["jm"]
        + (C_CEIL + 3.0) * max(q["jp"], q["jm"])
    )


def _drag_rad(rotor_block):
    val = rotor_block["drag"]["value"]
    per = rotor_block["drag"]["per"]
    if per == "rad_per_s":
        return val
    if per == "Hz":
        return val / (2.0 * PI)
    raise ValueError(f"unknown drag convention {per!r}")


def _held_root(world, tau):
    T = world["temperature_K"]
    kbt = _kbt_pn_nm(T)
    ion = world["ion"]
    pop = world["population"]
    rot = world["rotor"]
    cP, cN = ion["start_mM"]["P"], ion["start_mM"]["N"]
    kap = pop["capacity_fmol_s"]
    Nr = rot["count"]
    c_spt = pop["steps_per_turn"]
    lam = pop["load_share"]
    gamma = _drag_rad(rot)
    th = 2.0 * PI / c_spt
    x = math.log(cN / cP)
    bp = kap * cP * N_F / Nr
    bm = kap * cN * N_F / Nr
    w0 = -th * tau / kbt
    r = th * th * gamma / kbt
    q = _solve_root(bp, bm, lam, w0, r)
    q.update(
        x=x,
        w0=w0,
        r=r,
        X=x + q["w"],
        omega=th * q["j"],
        th=th,
        kbt=kbt,
        Nr=Nr,
        gamma=gamma,
        tau=tau,
        lam=lam,
        cP=cP,
        cN=cN,
        kap=kap,
    )
    ka_parts = abs(math.log(kap))
    rate_parts = abs(math.log(cP))
    x_parts = abs(math.log(cP)) + abs(math.log(cN))
    load_parts = abs(w0) + abs(r * q["j"])
    q["plus_parts"] = ka_parts + rate_parts + lam * load_parts
    q["minus_parts"] = q["plus_parts"] + x_parts + load_parts
    return q


def _held_rates(q):
    Nr, g, om, tau, kbt, j = q["Nr"], q["gamma"], q["omega"], q["tau"], q["kbt"], q["j"]
    return {
        "theta": om,
        "omega": om,
        "drag_heat": Nr * g * om * om * 1e-9,
        "external_work": Nr * tau * om * 1e-9,
        "population_work": Nr * kbt * j * q["w"] * 1e-9,
        "kinetic_heat": -Nr * kbt * j * q["X"] * 1e-9,
        "forward": q["jp"] * Nr / N_F,
        "reverse": q["jm"] * Nr / N_F,
    }


def _held_Ey_ceil(series, q):
    ej = _e_j_ceil(q)
    Nr, g, th, kbt, lam, r, tau, w0, x = (
        q["Nr"],
        q["gamma"],
        q["th"],
        q["kbt"],
        q["lam"],
        q["r"],
        q["tau"],
        q["w0"],
        q["x"],
    )
    j, jp, jm, w, X = q["j"], q["jp"], q["jm"], q["w"], q["X"]
    if series in ("theta", "omega"):
        return th * ej
    if series == "drag_heat":
        return Nr * g * th * th * (2.0 * abs(j) + ej) * ej * 1e-9
    if series == "external_work":
        return Nr * abs(tau) * th * ej * 1e-9
    if series == "population_work":
        return (
            Nr
            * kbt
            * 1e-9
            * (
                (abs(w) + r * abs(j) + r * ej) * ej
                + C_CEIL * abs(w) * max(jp, jm) * U
                + 13.0 * abs(j) * (abs(w0) + r * abs(j)) * U
            )
        )
    if series == "kinetic_heat":
        x_parts = abs(math.log(q["cP"])) + abs(math.log(q["cN"]))
        return (
            Nr
            * kbt
            * 1e-9
            * (
                (abs(X) + r * abs(j) + r * ej) * ej
                + C_CEIL * abs(X) * max(jp, jm) * U
                + abs(j)
                * (9.0 * (abs(x) + abs(w)) + 3.0 * x_parts + 13.0 * (abs(w0) + r * abs(j)))
                * U
            )
        )
    if series == "forward":
        tie = abs(jp - jm) <= 4096.0 * U * (jp + jm)
        if jp >= jm or tie:
            return (Nr / N_F) * (
                lam * r * jp * (1.0 + 2.0 * lam * r * ej) * ej + (C_CEIL * jp + C_CEIL * jm) * U
            )
        return (Nr / N_F) * (lam * r * jp * (1.0 + 2.0 * lam * r * ej) * ej + C_CEIL * jp * U)
    if series == "reverse":
        oml = 1.0 - lam
        tie = abs(jp - jm) <= 4096.0 * U * (jp + jm)
        if jm >= jp or tie:
            return (Nr / N_F) * (
                oml * r * jm * (1.0 + 2.0 * oml * r * ej) * ej + (C_CEIL * jm + C_CEIL * jp) * U
            )
        return (Nr / N_F) * (oml * r * jm * (1.0 + 2.0 * oml * r * ej) * ej + C_CEIL * jm * U)
    raise KeyError(series)


def _held_K(series, q):
    if series == "omega":
        return K_OMEGA
    if series == "forward":
        tie = abs(q["jp"] - q["jm"]) <= 4096.0 * U * (q["jp"] + q["jm"])
        return K_LARGE if (q["jp"] >= q["jm"] or tie) else K_SMALL
    if series == "reverse":
        tie = abs(q["jp"] - q["jm"]) <= 4096.0 * U * (q["jp"] + q["jm"])
        return K_LARGE if (q["jm"] >= q["jp"] or tie) else K_SMALL
    return K_ACC


def _held_gap_bound_ceil(segs, t, h):
    C = 0.0
    best = 0.0
    for t0, t1, q in segs:
        if t0 >= t:
            break
        te = min(t, t1)
        Jp = q["jp"] * q["Nr"] / N_F
        Jm = q["jm"] * q["Nr"] / N_F
        Jnet = Jp - Jm
        C_end = C + Jnet * (te - t0)
        C_max_k = max(abs(C), abs(C_end))
        if Jp + Jm > 0.0:
            rb = U * (
                (C_CEIL * Jp + C_CEIL * Jm + C_CEIL * max(Jp, Jm)) / (Jp + Jm)
                + 18.0
                + 2.0 * (C_max_k + h * abs(Jnet)) / (h * (Jp + Jm))
            )
            best = max(best, rb)
        C = C_end
    return best


def _pool_eval(m, tau, locked, world):
    T = world["temperature_K"]
    kbt = _kbt_pn_nm(T)
    ion, mem, pop, rot = world["ion"], world["membrane"], world["population"], world["rotor"]
    z = ion["valence"]
    vP, vN = ion["volumes_pL"]["P"], ion["volumes_pL"]["N"]
    nP0 = ion["start_mM"]["P"] * vP
    nN0 = ion["start_mM"]["N"] * vN
    nP, nN = nP0 - m, nN0 + m
    cP, cN = nP / vP, nN / vN
    C_pF = mem["capacitance_pF"]
    V_mV = mem["start_voltage_mV"] - z * F_CONST * m / C_pF
    psi = E_CHG * (V_mV * 1e-3) / (K_B * T)
    if locked:
        return dict(
            nP=nP,
            nN=nN,
            V=V_mV,
            psi=psi,
            j=0.0,
            jp=0.0,
            jm=0.0,
            J=0.0,
            Jp=0.0,
            Jm=0.0,
            fp=1.0,
            j_free=0.0,
            omega=0.0,
            w=0.0,
            X=0.0,
            drag_heat=0.0,
            external_work=0.0,
            population_work=0.0,
            kinetic_heat=0.0,
            plus_parts=0.0,
            minus_parts=0.0,
            mat_rate=0.0,
            chg_rate=0.0,
        )
    Nr, gamma = rot["count"], _drag_rad(rot)
    kap, c_spt, lam, zeta = (
        pop["capacity_fmol_s"],
        pop["steps_per_turn"],
        pop["load_share"],
        pop["voltage_share"],
    )
    th = 2.0 * PI / c_spt
    x = math.log(cN / cP) - z * psi
    bp = kap * cP * math.exp(zeta * z * psi) * N_F / Nr
    bm = kap * cN * math.exp(-(1.0 - zeta) * z * psi) * N_F / Nr
    w0 = -th * tau / kbt
    r = th * th * gamma / kbt
    q = _solve_root(bp, bm, lam, w0, r)
    J, Jp, Jm = q["j"] * Nr / N_F, q["jp"] * Nr / N_F, q["jm"] * Nr / N_F
    om = th * q["j"]
    X = x + q["w"]
    psi_parts = abs(psi)
    load_parts = abs(w0) + abs(r * q["j"])
    plus_parts = (
        abs(math.log(kap)) + abs(math.log(cP)) + abs(zeta * z) * psi_parts + lam * load_parts
    )
    minus_parts = (
        plus_parts + abs(math.log(cP)) + abs(math.log(cN)) + abs(z) * psi_parts + load_parts
    )
    mat_rate = (Jp / nP + Jm / nN) / q["fp"]
    dJ_dpsi = (zeta * Jp + (1.0 - zeta) * Jm) / q["fp"]
    chg_rate = (z * CHARGE_PER_FMOL / (C_pF * 1e-12)) * (F_CONST / (R_CONST * T)) * dJ_dpsi
    return dict(
        nP=nP,
        nN=nN,
        V=V_mV,
        psi=psi,
        j=q["j"],
        jp=q["jp"],
        jm=q["jm"],
        J=J,
        Jp=Jp,
        Jm=Jm,
        fp=q["fp"],
        j_free=q["j_free"],
        omega=om,
        w=q["w"],
        X=X,
        drag_heat=Nr * gamma * om * om * 1e-9,
        external_work=Nr * tau * om * 1e-9,
        population_work=Nr * kbt * q["j"] * q["w"] * 1e-9,
        kinetic_heat=-Nr * kbt * q["j"] * X * 1e-9,
        plus_parts=plus_parts,
        minus_parts=minus_parts,
        mat_rate=mat_rate,
        chg_rate=chg_rate,
    )


def _integrate_arm4(world, h, method="ars222", plant=None):
    steps = round(world["end_s"] / h)
    m = 0.0
    acc = dict(
        theta=0.0,
        drag_heat=0.0,
        external_work=0.0,
        population_work=0.0,
        kinetic_heat=0.0,
        forward=0.0,
        reverse=0.0,
    )
    gap_max = 0.0
    stats = dict(
        max_plus=0.0,
        max_minus=0.0,
        max_mat=0.0,
        max_chg=0.0,
        min_heat_ratio=10.0,
        min_flux=1e99,
        max_re=0.0,
    )
    traj = {}
    th = 2.0 * PI / world["population"]["steps_per_turn"]
    r_val = th * th * _drag_rad(world["rotor"]) / _kbt_pn_nm(world["temperature_K"])

    def controls(t):
        tau = 0.0
        for ts, v in world["torque_pN_nm"]:
            if t >= ts - 1e-12:
                tau = v
        lk = 0
        for ts, v in world["lock"]:
            if t >= ts - 1e-12:
                lk = v
        return tau, bool(lk)

    for step in range(steps + 1):
        t = step * h
        tau, lk = controls(t)
        ev = _pool_eval(m, tau, lk, world)
        if not lk:
            stats["max_plus"] = max(stats["max_plus"], ev["plus_parts"])
            stats["max_minus"] = max(stats["max_minus"], ev["minus_parts"])
            stats["max_mat"] = max(stats["max_mat"], h * ev["mat_rate"])
            stats["max_chg"] = max(stats["max_chg"], h * ev["chg_rate"])
            stats["min_flux"] = min(stats["min_flux"], ev["Jp"], ev["Jm"])
            stats["max_re"] = max(stats["max_re"], r_val * _e_j_ceil(ev))
        if step % max(1, round((1.0 / 32.0) / h)) == 0:
            traj[round(t, 10)] = dict(
                m=m,
                n_P=ev["nP"],
                n_N=ev["nN"],
                V_PN=ev["V"],
                omega=ev["omega"],
                theta=acc["theta"],
                drag_heat=acc["drag_heat"],
                external_work=acc["external_work"],
                population_work=acc["population_work"],
                kinetic_heat=acc["kinetic_heat"],
                forward=acc["forward"],
                reverse=acc["reverse"],
                gap=gap_max,
            )
        if step == steps:
            break
        if lk:
            continue
        dm_rate = (lambda e: e["Jp"]) if plant == "P7" else (lambda e: e["J"])
        if method == "rk4":
            e1 = ev
            e2 = _pool_eval(m + 0.5 * h * dm_rate(e1), tau, False, world)
            e3 = _pool_eval(m + 0.5 * h * dm_rate(e2), tau, False, world)
            e4 = _pool_eval(m + h * dm_rate(e3), tau, False, world)
            m += (h / 6.0) * (dm_rate(e1) + 2 * dm_rate(e2) + 2 * dm_rate(e3) + dm_rate(e4))
            for k, ek in (
                ("theta", "omega"),
                ("drag_heat", "drag_heat"),
                ("external_work", "external_work"),
                ("population_work", "population_work"),
                ("kinetic_heat", "kinetic_heat"),
                ("forward", "Jp"),
                ("reverse", "Jm"),
            ):
                acc[k] += (h / 6.0) * (e1[ek] + 2 * e2[ek] + 2 * e3[ek] + e4[ek])
        elif method == "euler":
            e1 = ev
            m += h * dm_rate(e1)
            for k, ek in (
                ("theta", "omega"),
                ("drag_heat", "drag_heat"),
                ("external_work", "external_work"),
                ("population_work", "population_work"),
                ("kinetic_heat", "kinetic_heat"),
                ("forward", "Jp"),
                ("reverse", "Jm"),
            ):
                acc[k] += h * e1[ek]
        elif method == "ars222":
            e1 = ev
            e2 = _pool_eval(m + GAMMA_A * h * dm_rate(e1), tau, False, world)
            if e1["drag_heat"] > 0:
                stats["min_heat_ratio"] = min(
                    stats["min_heat_ratio"], e2["drag_heat"] / e1["drag_heat"]
                )
            if e1["kinetic_heat"] > 0:
                stats["min_heat_ratio"] = min(
                    stats["min_heat_ratio"], e2["kinetic_heat"] / e1["kinetic_heat"]
                )
            m_next = m + h * (DELTA_ARS * dm_rate(e1) + (1.0 - DELTA_ARS) * dm_rate(e2))
            e_end = _pool_eval(m_next, tau, False, world)
            net_step = h * (DELTA_ARS * e1["J"] + (1.0 - DELTA_ARS) * e2["J"])
            Ft = 0.5 * h * (e1["Jp"] + e_end["Jp"])
            Bt = 0.5 * h * (e1["Jm"] + e_end["Jm"])
            g = net_step - (Ft - Bt)
            denom = max(Ft + Bt, abs(g))
            r_step = abs(g) / denom if denom > 0 else 0.0
            gap_max = max(gap_max, r_step)
            if Ft >= Bt:
                f_inc, b_inc = max(Bt + net_step, 0.0), max(Bt, -net_step)
            else:
                f_inc, b_inc = max(Ft, net_step), max(Ft - net_step, 0.0)
            m = m_next
            for k, ek in (
                ("theta", "omega"),
                ("drag_heat", "drag_heat"),
                ("external_work", "external_work"),
                ("population_work", "population_work"),
                ("kinetic_heat", "kinetic_heat"),
            ):
                acc[k] += h * (DELTA_ARS * e1[ek] + (1.0 - DELTA_ARS) * e2[ek])
            acc["forward"] += f_inc
            acc["reverse"] += b_inc
    stats["gap_max"] = gap_max
    return traj, stats


def check_determinism_and_schema(v3):
    expected = draw_worlds.render_json(draw_worlds.build_inputs())
    actual = V3_WORLDS_PATH.read_text(encoding="utf-8")
    assert actual == expected, "worlds.json does not match deterministic draw_worlds.py output"
    assert v3["schema"] == "rotary-load inputs, version 3"
    assert v3["draw_seed"] == 20261202
    assert len(v3["worlds"]) == 30, f"expected 30 worlds, got {len(v3['worlds'])}"
    assert len(v3["runs"]) == 62, f"expected 62 runs, got {len(v3['runs'])}"
    # Check ENGINE-CONSTANTS-2026-12-02.json schema and ceilings (pure stdlib, no cells import)
    ec = _read_unique_json(CONSTANTS_PATH)
    expected_keys = sorted(
        (
            "kind",
            "build_revision",
            "bracket_halvings",
            "c_forward",
            "c_reverse",
            "c_net",
            "argument_bound",
        )
    )
    assert sorted(ec) == expected_keys, f"ENGINE-CONSTANTS keys mismatch: {sorted(ec)}"
    assert ec["kind"] == "rotary-load engine constants, version 3"
    assert isinstance(ec["build_revision"], str) and HEX40.fullmatch(ec["build_revision"])
    assert (
        isinstance(ec["bracket_halvings"], int)
        and not isinstance(ec["bracket_halvings"], bool)
        and ec["bracket_halvings"] >= L_BR_CEIL
    )
    for k in ("c_forward", "c_reverse", "c_net"):
        assert isinstance(ec[k], (int, float)) and not isinstance(ec[k], bool)
        assert 0.0 <= ec[k] <= C_CEIL
    assert ec["argument_bound"] == ARGUMENT_BOUND
    # Verify 70-digit Decimal constant precision hygiene against 80-digit evaluation (D459)
    with localcontext() as ctx70:
        ctx70.prec = 70
        two_pi_70 = Decimal(2) * draw_worlds.PI_DEC
        u_70 = Decimal(1) / Decimal(2**53)
        two_neg52_70 = Decimal(1) / Decimal(2**52)
    with localcontext() as ctx80:
        ctx80.prec = 80
        two_pi_80 = Decimal(2) * draw_worlds.PI_DEC
        u_80 = Decimal(1) / Decimal(2**53)
        two_neg52_80 = Decimal(1) / Decimal(2**52)
        assert abs(two_pi_70 - two_pi_80) / two_pi_80 < Decimal("1e-60")
        assert abs(u_70 - u_80) / u_80 < Decimal("1e-65")
        assert abs(two_neg52_70 - two_neg52_80) / two_neg52_80 < Decimal("1e-65")
    # Check unique run names, valid worlds, X2 rules, and exact rational grid alignment
    seen_runs = set()
    for run in v3["runs"]:
        name = run["name"]
        assert name not in seen_runs, f"duplicate run name {name}"
        seen_runs.add(name)
        assert run["world"] in v3["worlds"], f"unknown world {run['world']}"
        assert run["expects"] is None
        w = v3["worlds"][run["world"]]
        if run["arm"] in (3, 4, 5):
            h = Fraction(str(run["step"]["s"]))
            assert (Fraction(str(w["end_s"])) / h).denominator == 1, (
                f"{name}: step does not divide end_s"
            )
            for sched_key in ("torque_pN_nm", "lock"):
                for t_sw, _ in w[sched_key]:
                    assert (Fraction(str(t_sw)) / h).denominator == 1, (
                        f"{name}: {sched_key} time {t_sw} off grid"
                    )
            if run["role"] in ("judged", "support"):
                assert run["energy_check"] == {"cap": 0.002}, (
                    f"{name}: honest run must carry X2 cap 0.002"
                )
            else:
                assert run["energy_check"] is None, f"{name}: plant run must not carry X2 (D417)"
        else:
            assert run["arm"] == 6
            assert (
                run["energy_check"] is None and run["step"] is None and isinstance(run["seed"], int)
            )
    print(
        "[PASS] 1. Determinism, unique-key JSON, version-3 schema, ENGINE-CONSTANTS, "
        "70-digit Decimal hygiene, X2 rules, and exact grid alignment"
    )


def check_distinctness_from_prior(v3):
    v1 = _read_unique_json(V1_INPUTS_PATH)
    v1_blocks = {_canonical(blk): name for name, blk in v1["worlds"].items()}
    v3_blocks = set()
    for name, blk in v3["worlds"].items():
        c = _canonical(blk)
        assert c not in v3_blocks, f"duplicate internal v3 world: {name}"
        v3_blocks.add(c)
        assert c not in v1_blocks, f"v3 world {name} duplicates v1 world!"
        if name in v1["worlds"]:
            assert blk["temperature_K"] != v1["worlds"][name]["temperature_K"]
    sw_v1 = [t for t, _ in v1["worlds"]["T5f"]["torque_pN_nm"]]
    sw_v3 = [t for t, _ in v3["worlds"]["T5f"]["torque_pN_nm"]]
    assert sw_v1 != sw_v3 and len(sw_v3) == 19  # t=0 + 18 switches
    # Arm 5 T5r unequal reversing levels
    lv_t5r = sorted({v for _, v in v3["worlds"]["T5r"]["torque_pN_nm"]})
    assert len(lv_t5r) == 2 and lv_t5r[0] < 0 < lv_t5r[1] and abs(lv_t5r[0]) != abs(lv_t5r[1])
    # Arm 6 seeds & retry seeds disjoint from v1, and non-dyadic A - w
    v1_seeds = {r["seed"] for r in v1["runs"] if r["seed"] is not None} | set(
        v1["retry"]["arm6_seeds"].values()
    )
    v3_seeds = {r["seed"] for r in v3["runs"] if r["seed"] is not None} | set(
        v3["retry"]["arm6_seeds"].values()
    )
    assert v1_seeds.isdisjoint(v3_seeds), "Arm 6 seeds overlap with v1!"
    for wname in ("G6a", "G6c"):
        reg = v3["worlds"][wname]["register"]
        q = reg["drive_kBT"] - reg["load_kBT"]
        assert not _is_dyadic_exact(q), f"{wname}: A - w = {q} must be non-dyadic!"
    assert (
        v3["worlds"]["G6b"]["register"]["drive_kBT"] == v3["worlds"]["G6b"]["register"]["load_kBT"]
    )

    # Strict distinctness from frozen rotary-load-v2 (via frozen git tag when git repo is present)
    v2_checked = False
    if (REPO_ROOT / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", V2_CRITERIA_REF],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"failed to read frozen v2 worlds via git: {proc.stderr}"
        v2 = _loads_unique_json(proc.stdout)
        v2_blocks = {_canonical(blk): name for name, blk in v2["worlds"].items()}
        for name, blk in v3["worlds"].items():
            assert _canonical(blk) not in v2_blocks, f"v3 world {name} duplicates v2 world!"
        sw_v2 = [t for t, _ in v2["worlds"]["T5f"]["torque_pN_nm"]]
        assert sw_v2 != sw_v3, "Arm 5 T5f switch schedule duplicates v2!"
        v2_seeds = {r["seed"] for r in v2["runs"] if r["seed"] is not None} | set(
            v2["retry"]["arm6_seeds"].values()
        )
        assert v2_seeds.isdisjoint(v3_seeds), "Arm 6 seeds overlap with v2!"
        v2_checked = True

    v2_note = " and frozen rotary-load-v2" if v2_checked else " (no .git for v2 tag check)"
    print(
        f"[PASS] 2. Strict distinctness from frozen rotary-load-v1{v2_note} "
        "(30 worlds, Arm 5 schedule, Arm 6 non-dyadic & seeds)"
    )


def check_domains_and_discrimination(v3):
    worlds = v3["worlds"]
    # --- Arm 3 ---
    arm3_names = [
        "L1-0",
        "L1-h",
        "L1-1",
        "L2-0",
        "L2-h",
        "L2-1",
        "L3-0",
        "L3-h",
        "L3-1",
        "SR-0",
        "SR-h",
        "SR-1",
        "T-0",
        "T-h",
        "T-1",
        "Z-0",
        "Z-h",
        "Z-1",
        "S",
        "P",
        "R",
        "H",
    ]
    arm3_q = {}
    max_mp = 0.0
    max_re = 0.0
    min_flux = 1e99
    for wname in arm3_names:
        w = worlds[wname]
        tau = w["torque_pN_nm"][0][1]
        q = _held_root(w, tau)
        arm3_q[wname] = q
        ej = _e_j_ceil(q)
        max_mp = max(max_mp, q["minus_parts"])
        max_re = max(max_re, q["r"] * ej)
        Jp, Jm = q["jp"] * q["Nr"] / N_F, q["jm"] * q["Nr"] / N_F
        min_flux = min(min_flux, Jp, Jm)
        assert q["plus_parts"] <= ARGUMENT_BOUND and q["minus_parts"] <= ARGUMENT_BOUND
        assert q["r"] * ej <= 2.0**-20
        assert Jp >= 1e-20 > NORMAL_FLOOR and Jm >= 1e-20 > NORMAL_FLOOR
    # Verify L1 failing shape & SR strong ratio
    w_l1 = worlds["L1-0"]
    ratio_l1 = w_l1["ion"]["start_mM"]["P"] / w_l1["ion"]["start_mM"]["N"]
    rb_l1 = arm3_q["L1-0"]["r"] * (
        w_l1["population"]["capacity_fmol_s"] * w_l1["ion"]["start_mM"]["P"] * N_F
    )
    assert 140.0 <= ratio_l1 <= 250.0 and 0.003 <= rb_l1 <= 0.01
    w_sr = worlds["SR-0"]
    ratio_sr = w_sr["ion"]["start_mM"]["P"] / w_sr["ion"]["start_mM"]["N"]
    assert 1e4 <= ratio_sr <= 1e6
    # Verify stall |X*| <= 1e-14 in high-precision decimal
    with localcontext() as ctx:
        ctx.prec = 70
        w_s = worlds["S"]
        dT = Decimal(w_s["temperature_K"])
        dkbt = draw_worlds.K_B_DEC * dT * Decimal(10) ** 21
        dth = Decimal(2) * draw_worlds.PI_DEC / Decimal(w_s["population"]["steps_per_turn"])
        dx = (Decimal(w_s["ion"]["start_mM"]["N"]) / Decimal(w_s["ion"]["start_mM"]["P"])).ln()
        dw0 = -dth * Decimal(w_s["torque_pN_nm"][0][1]) / dkbt
        assert abs(dx + dw0) <= Decimal("1e-14"), f"stall |X*|={abs(dx + dw0)}"
    print(
        f"[PASS] 3a. Arm 3 (22 worlds): max minus_parts={max_mp:.2f}<=60, "
        f"max r*ebar={max_re:.2e}<=9.54e-7, "
        f"min_flux={min_flux:.2e}>>2^-1022, L1 ratio={ratio_l1:.1f}, SR ratio={ratio_sr:.1f}"
    )

    # --- Arm 4 ---
    arm4_data = {}
    for wname in ("W4a", "W4b"):
        w = worlds[wname]
        anchor = w["membrane"]["capacitance_pF"] * 1e-12 * w["membrane"]["start_voltage_mV"] * 1e-3
        nP0 = w["ion"]["start_mM"]["P"] * w["ion"]["volumes_pL"]["P"]
        nN0 = w["ion"]["start_mM"]["N"] * w["ion"]["volumes_pL"]["N"]
        ctr_P = nP0 - anchor / CHARGE_PER_FMOL
        ctr_N = nN0 + anchor / CHARGE_PER_FMOL
        assert ctr_P > 0 and ctr_N > 0
        ref_t, _ = _integrate_arm4(w, 1.0 / 2048.0, method="rk4")
        t1, s1 = _integrate_arm4(w, 1.0 / 32.0, method="ars222")
        t2, s2 = _integrate_arm4(w, 1.0 / 64.0, method="ars222")
        t3, s3 = _integrate_arm4(w, 1.0 / 128.0, method="ars222")
        assert s1["max_minus"] <= ARGUMENT_BOUND and s1["max_re"] <= 2.0**-20
        assert s1["max_mat"] < EXPLICIT_STEP_BOUND and s1["max_chg"] < EXPLICIT_STEP_BOUND
        assert (
            s1["min_heat_ratio"] >= 0.5
            and s3["gap_max"] < 0.5
            and s1["min_flux"] >= 1e-20 > NORMAL_FLOOR
        )
        # Check reversal in W4a
        if wname == "W4a":
            assert (
                ref_t[0.0]["omega"] > 0 and ref_t[2.5]["omega"] < 0 and ref_t[4.5]["omega"] == 0.0
            )
            assert ref_t[2.5]["m"] > 0 and ref_t[8.0]["m"] < 0
        # Check class-S order & no one-sided trigger at both ceilings and filed constants
        times_cmp = sorted(t for t in ref_t if t > 0)
        for ser in (
            "theta",
            "omega",
            "drag_heat",
            "external_work",
            "population_work",
            "kinetic_heat",
            "forward",
            "reverse",
            "n_P",
            "n_N",
            "V_PN",
            "gap",
        ):
            if wname == "W4b" and ser == "external_work":
                continue
            d2 = max(abs(t2[t][ser] - t1[t][ser]) for t in times_cmp)
            d1 = max(abs(t3[t][ser] - t2[t][ser]) for t in times_cmp)
            if ser == "gap":
                sc = 1.0
            elif ser == "V_PN":
                vals = [ref_t[t]["V_PN"] for t in sorted(ref_t)]
                tv = sum(abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1))
                sc = max(abs(w["membrane"]["start_voltage_mV"]), tv)
            elif ser in ("n_P", "n_N"):
                vals_m = [ref_t[t]["m"] for t in sorted(ref_t)]
                s_m = sum(abs(vals_m[i + 1] - vals_m[i]) for i in range(len(vals_m) - 1))
                sc = max(max(abs(ref_t[t][ser]) for t in sorted(ref_t)), s_m)
            else:
                vals = [ref_t[t][ser] for t in sorted(ref_t)]
                sc = sum(abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1))
            for k4 in (K4_FILED, K4_CEIL):
                er = k4 * (8 * 128 + 1) * U * sc
                # Either BOTH resolved (> 10 er) with q in [1.5, 2.5] or BOTH unresolved
                both_res = d1 > 10.0 * er and d2 > 10.0 * er
                both_unres = d1 <= 10.0 * er and d2 <= 10.0 * er
                assert both_res or both_unres, (
                    f"{wname} {ser}: one-sided order "
                    f"(d1/10er={d1 / (10 * er):.3f}, d2/10er={d2 / (10 * er):.3f})"
                )
                if both_res:
                    q_ord = math.log2(d2 / d1)
                    assert 1.5 <= q_ord <= 2.5, f"{wname} {ser}: q={q_ord}"
        arm4_data[wname] = (w, ref_t, t1, t2, t3, s1, s3)
    arm4_mp = max(arm4_data[n][5]["max_minus"] for n in ("W4a", "W4b"))
    arm4_hr = min(arm4_data[n][5]["min_heat_ratio"] for n in ("W4a", "W4b"))
    arm4_gap = max(arm4_data[n][6]["gap_max"] for n in ("W4a", "W4b"))
    print(
        f"[PASS] 3b. Arm 4 (W4a, W4b): max minus_parts={arm4_mp:.2f}<=60, "
        f"min_heat_ratio={arm4_hr:.4f}>=0.5, max_gap={arm4_gap:.2e}<<0.5, all S-orders clean"
    )

    # --- Arm 5 ---
    t5c = worlds["T5c"]
    sw_t5 = t5c["torque_pN_nm"]
    segs_t5c = []
    for i, (t0, tau_k) in enumerate(sw_t5):
        t1 = sw_t5[i + 1][0] if i + 1 < len(sw_t5) else t5c["end_s"]
        qk = _held_root(t5c, tau_k)
        assert qk["plus_parts"] <= ARGUMENT_BOUND and qk["minus_parts"] <= ARGUMENT_BOUND
        assert qk["r"] * _e_j_ceil(qk) <= 2.0**-20
        assert qk["j"] > 0.0  # both levels short of stall
        segs_t5c.append((t0, t1, qk))
    gap_t5c = _held_gap_bound_ceil(segs_t5c, 4.0, 1.0 / 256.0)
    assert gap_t5c < 1e-11
    print(
        f"[PASS] 3c. Arm 5 (T5f, T5r, T5c): 18 switches verified, "
        f"T5c multi-segment e_gap(4s, h=1/256)={gap_t5c:.3e}"
    )

    # --- Planted-Fault Discrimination Table P1-P22 (at ceilings) ---
    ratios = []

    # P1: L2-0 h=1/256, population_work = 0
    q = arm3_q["L2-0"]
    rh = _held_rates(q)
    tol = _held_Ey_ceil("population_work", q) + K_ACC * 257 * U * abs(rh["population_work"])
    ratios.append(
        (
            "P1",
            "L2-0 h=1/256",
            "C3.1 population_work (or rotor_energy stop)",
            abs(rh["population_work"]) / tol,
        )
    )

    # P2: Z-h h=1/16, X = x - w
    q = arm3_q["Z-h"]
    rh = _held_rates(q)
    qp2 = _held_root(worlds["Z-h"], -worlds["Z-h"]["torque_pN_nm"][0][1])
    rp2 = _held_rates(qp2)
    rp2["population_work"] = q["kbt"] * qp2["j"] * q["w0"] * 1e-9
    rp2["external_work"] = worlds["Z-h"]["torque_pN_nm"][0][1] * qp2["omega"] * 1e-9
    rp2["kinetic_heat"] = -q["kbt"] * qp2["j"] * (q["x"] - q["w0"]) * 1e-9
    m_p2 = min(
        abs(rp2[s] - rh[s])
        / (_held_Ey_ceil(s, q) + _held_K(s, q) * (1 if s == "omega" else 17) * U * abs(rh[s]))
        for s in (
            "omega",
            "theta",
            "forward",
            "reverse",
            "external_work",
            "population_work",
            "kinetic_heat",
        )
    )
    ratios.append(("P2", "Z-h h=1/16", "C3.1 min(7 series) (or energy stop)", m_p2))

    # P3: S h=1/16, slip mode kappa/20
    q = arm3_q["S"]
    rh = _held_rates(q)
    js_p3 = (q["kap"] / 20.0) * q["cP"] * (1.0 - math.exp(q["x"])) * N_F
    tol = _held_Ey_ceil("theta", q) + K_ACC * 17 * U * abs(rh["theta"])
    ratios.append(
        ("P3", "S h=1/16", "C3.1 theta (or rotor_turns stop)", abs(q["th"] * js_p3) / tol)
    )

    # P4: no load in reverse rate on L2-h h=1/256 and T5c h=1/256
    def _solve_p4(world, tau):
        kbt_l = _kbt_pn_nm(world["temperature_K"])
        cP, cN = world["ion"]["start_mM"]["P"], world["ion"]["start_mM"]["N"]
        kap, c_spt, lam = (
            world["population"]["capacity_fmol_s"],
            world["population"]["steps_per_turn"],
            world["population"]["load_share"],
        )
        Nr, g = world["rotor"]["count"], _drag_rad(world["rotor"])
        th_l = 2.0 * PI / c_spt
        bp, bm = kap * cP * N_F / Nr, kap * cN * N_F / Nr
        w0, r_l = -th_l * tau / kbt_l, th_l * th_l * g / kbt_l
        lo, hi = 0.0, (bp - bm) * math.exp(-lam * w0)
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if mid - (bp - bm) * math.exp(-lam * (w0 + r_l * mid)) > 0:
                hi = mid
            else:
                lo = mid
        j = 0.5 * (lo + hi)
        w_l = w0 + r_l * j
        jp, jm = bp * math.exp(-lam * w_l), bm * math.exp(-lam * w_l)
        om = th_l * j
        return dict(
            omega=om,
            theta=om,
            drag_heat=Nr * g * om * om * 1e-9,
            external_work=Nr * tau * om * 1e-9,
            population_work=Nr * kbt_l * j * w_l * 1e-9,
            kinetic_heat=-Nr * kbt_l * j * (math.log(cN / cP) + w_l) * 1e-9,
            forward=jp * Nr / N_F,
            reverse=jm * Nr / N_F,
        )

    q = arm3_q["L2-h"]
    rh = _held_rates(q)
    rp4 = _solve_p4(worlds["L2-h"], 0.0)
    m_p4_a = min(
        abs(rp4[s] - rh[s])
        / (_held_Ey_ceil(s, q) + _held_K(s, q) * (1 if s == "omega" else 257) * U * abs(rh[s]))
        for s in (
            "omega",
            "theta",
            "drag_heat",
            "population_work",
            "kinetic_heat",
            "forward",
            "reverse",
        )
    )
    segs_p4_t5c = [(a, b, _solve_p4(t5c, qk["tau"])) for a, b, qk in segs_t5c]
    m_p4_b = 1e99
    S5 = 4 * 256
    for s in (
        "omega",
        "theta",
        "drag_heat",
        "external_work",
        "population_work",
        "kinetic_heat",
        "forward",
        "reverse",
    ):
        if s == "omega":
            q0 = segs_t5c[0][2]
            rh0 = _held_rates(q0)
            sig = abs(segs_p4_t5c[0][2]["omega"] - rh0["omega"])
            tol = _held_Ey_ceil("omega", q0) + K_OMEGA * U * abs(rh0["omega"])
        else:
            vh = sum((b - a) * _held_rates(qk)[s] for a, b, qk in segs_t5c)
            vp = sum((b - a) * rp[s] for a, b, rp in segs_p4_t5c)
            sc = sum((b - a) * abs(_held_rates(qk)[s]) for a, b, qk in segs_t5c)
            ey = sum((b - a) * _held_Ey_ceil(s, qk) for a, b, qk in segs_t5c)
            Kf = max(_held_K(s, qk) for _, _, qk in segs_t5c)
            sig, tol = abs(vp - vh), ey + Kf * (S5 + 1) * U * sc
        m_p4_b = min(m_p4_b, sig / tol)
    ratios.append(("P4", "L2-h & T5c h=1/256", "C3.1/C5.1 min(all series)", min(m_p4_a, m_p4_b)))

    # P5: T5f h=1/256, mean-speed drag_heat
    t5f = worlds["T5f"]
    g_t5f = _drag_rad(t5f["rotor"])
    sw_f = t5f["torque_pN_nm"]
    th_f = sum(
        ((sw_f[i + 1][0] if i + 1 < len(sw_f) else 4.0) - t0) * (lv / g_t5f)
        for i, (t0, lv) in enumerate(sw_f)
    )
    D_f = sum(
        ((sw_f[i + 1][0] if i + 1 < len(sw_f) else 4.0) - t0) * (lv * lv / g_t5f) * 1e-9
        for i, (t0, lv) in enumerate(sw_f)
    )
    D_short = g_t5f * th_f * th_f / 4.0 * 1e-9
    ratios.append(
        (
            "P5",
            "T5f h=1/256",
            "C5.1 drag_heat (or rotor_energy stop)",
            abs(D_f - D_short) / (K_ACC * (S5 + 1) * U * D_f),
        )
    )

    # P6: H h=1/16 & T5f h=1/256, per-Hz read as per-rad/s
    q = arm3_q["H"]
    rh = _held_rates(q)
    w_h_p6 = json.loads(json.dumps(worlds["H"]))
    w_h_p6["rotor"]["drag"]["per"] = "rad_per_s"
    rp6 = _held_rates(_held_root(w_h_p6, 0.0))
    m_p6_H = min(
        abs(rp6[s] - rh[s])
        / (_held_Ey_ceil(s, q) + _held_K(s, q) * (1 if s == "omega" else 17) * U * abs(rh[s]))
        for s in (
            "omega",
            "theta",
            "drag_heat",
            "population_work",
            "kinetic_heat",
            "forward",
            "reverse",
        )
    )
    m_p6_t5f = (1.0 - 1.0 / (2.0 * PI)) / (K_ACC * (S5 + 1) * U)
    ratios.append(
        ("P6", "H h=1/16 & T5f h=1/256", "C3.1/C5.1 min(all series)", min(m_p6_H, m_p6_t5f))
    )

    # P7: W4a h=1/128, reverse ion not moved
    W4a, ref_a, t1a, t2a, t3a, _, _ = arm4_data["W4a"]
    tp7, _ = _integrate_arm4(W4a, 1.0 / 128.0, method="ars222", plant="P7")
    times_cmp = sorted(t for t in ref_a if t > 0)
    vals_m = [ref_a[t]["m"] for t in sorted(ref_a)]
    s_m = sum(abs(vals_m[i + 1] - vals_m[i]) for i in range(len(vals_m) - 1))
    vals_th = [ref_a[t]["theta"] for t in sorted(ref_a)]
    s_th = sum(abs(vals_th[i + 1] - vals_th[i]) for i in range(len(vals_th) - 1))

    def _arm4_tau(ser):
        d2 = max(abs(t2a[t][ser] - t1a[t][ser]) for t in times_cmp)
        d1 = max(abs(t3a[t][ser] - t2a[t][ser]) for t in times_cmp)
        est = max(d1 / 3.0, d2 / 12.0)
        if ser == "V_PN":
            vals = [ref_a[t][ser] for t in sorted(ref_a)]
            sc = max(
                abs(W4a["membrane"]["start_voltage_mV"]),
                sum(abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)),
            )
        elif ser in ("n_P", "n_N"):
            sc = max(max(abs(ref_a[t][ser]) for t in sorted(ref_a)), s_m)
        else:
            vals = [ref_a[t][ser] for t in sorted(ref_a)]
            sc = sum(abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1))
        return 3.0 * est + K4_CEIL * (8 * 128 + 1) * U * sc

    m_p7_s = min(
        max(abs(tp7[t][s] - ref_a[t][s]) for t in times_cmp) / _arm4_tau(s)
        for s in ("n_P", "n_N", "V_PN")
    )
    th_4 = 2.0 * PI / W4a["population"]["steps_per_turn"]
    Nr_4 = W4a["rotor"]["count"]
    kbt_4 = _kbt_pn_nm(W4a["temperature_K"])
    e_j_max_a = max(
        _e_j_ceil(
            _pool_eval(ref_a[t]["m"], 0.0 if t < 2.5 else W4a["torque_pN_nm"][1][1], False, W4a)
        )
        for t in times_cmp
        if not (4.5 <= t < 5.5)
    )
    nN0_a = W4a["ion"]["start_mM"]["N"] * W4a["ion"]["volumes_pL"]["N"]
    nP0_a = W4a["ion"]["start_mM"]["P"] * W4a["ion"]["volumes_pL"]["P"]
    tol_turns = (
        K4_CEIL * (8 * 128 + 1) * U * (s_th + th_4 * (N_F / Nr_4) * (nN0_a + s_m))
        + 2.0 * th_4 * e_j_max_a * 8.0
    )
    m_p7_turns = (
        abs(tp7[8.0]["theta"] - th_4 * (N_F / Nr_4) * (tp7[8.0]["n_N"] - tp7[0.0]["n_N"]))
        / tol_turns
    )
    ratios.append(
        ("P7", "W4a h=1/128", "C4.1(n_P,n_N,V_PN) & C4.2 turns (or stop)", min(m_p7_s, m_p7_turns))
    )

    # P8: L3-1 h=1/256, angle per fmol
    q = arm3_q["L3-1"]
    rh = _held_rates(q)
    tol = _held_Ey_ceil("theta", q) + K_ACC * 257 * U * abs(rh["theta"])
    ratios.append(
        (
            "P8",
            "L3-1 h=1/256",
            "C3.1 theta (or rotor_turns stop)",
            abs(rh["theta"] * (1.0 - 1.0 / N_F)) / tol,
        )
    )

    # P9: L2-0 h=1/256, drag torque lagged 1 step
    q = arm3_q["L2-0"]
    rh = _held_rates(q)
    h9 = 1.0 / 256.0
    j_lag = 0.0
    th_p9 = 0.0
    bp9, bm9 = q["kap"] * q["cP"] * N_F, q["kap"] * q["cN"] * N_F
    for _ in range(256):
        j_new = bp9 - bm9 * math.exp(q["r"] * j_lag)
        th_p9 += q["th"] * h9 * j_new
        j_lag = j_new
    tol = _held_Ey_ceil("theta", q) + K_ACC * 257 * U * abs(rh["theta"])
    ratios.append(
        ("P9", "L2-0 h=1/256", "C3.1 theta (or rotor_energy stop)", abs(th_p9 - rh["theta"]) / tol)
    )

    # P10: E plant
    ratios.append(("P10", "L1-0 h=1/256", "C3.2 structural zero (E)", float("inf")))

    # P11: W4a h=1/128, n_P never debited
    tol_mat = K4_CEIL * (8 * 128 + 1) * U * (nP0_a + nN0_a)
    sig_p11 = max(abs(ref_a[t]["m"]) for t in times_cmp)
    ratios.append(
        (
            "P11",
            "W4a h=1/128",
            "C4.2 material & C4.1 n_P",
            min(sig_p11 / tol_mat, sig_p11 / _arm4_tau("n_P")),
        )
    )

    # P12: W4a h=1/128, theta from forward alone
    sig_p12 = max(abs(th_4 * (N_F / Nr_4) * ref_a[t]["reverse"]) for t in times_cmp)
    ratios.append(
        (
            "P12",
            "W4a h=1/128",
            "C4.2 turns & C4.1 theta",
            min(sig_p12 / tol_turns, sig_p12 / _arm4_tau("theta")),
        )
    )

    # P13: W4a h=1/128, drag_heat at half
    vals_wp = [ref_a[t]["population_work"] for t in sorted(ref_a)]
    vals_wx = [ref_a[t]["external_work"] for t in sorted(ref_a)]
    vals_D = [ref_a[t]["drag_heat"] for t in sorted(ref_a)]
    s_wp = sum(abs(vals_wp[i + 1] - vals_wp[i]) for i in range(len(vals_wp) - 1))
    s_wx = sum(abs(vals_wx[i + 1] - vals_wx[i]) for i in range(len(vals_wx) - 1))
    s_D = sum(abs(vals_D[i + 1] - vals_D[i]) for i in range(len(vals_D) - 1))
    w_max_a = max(
        abs(
            _pool_eval(ref_a[t]["m"], 0.0 if t < 2.5 else W4a["torque_pN_nm"][1][1], False, W4a)[
                "w"
            ]
        )
        for t in times_cmp
        if not (4.5 <= t < 5.5)
    )
    tol_re = (
        K4_CEIL * (8 * 128 + 1) * U * (s_wp + s_wx + s_D)
        + 2.0 * Nr_4 * kbt_4 * w_max_a * e_j_max_a * 8.0 * 1e-9
    )
    sig_p13 = 0.5 * ref_a[8.0]["drag_heat"]
    ratios.append(
        (
            "P13",
            "W4a h=1/128",
            "C4.2 rotor_energy & C4.1 drag_heat",
            min(sig_p13 / tol_re, sig_p13 / _arm4_tau("drag_heat")),
        )
    )

    # P14: W4a 3 steps, explicit Euler
    eu1, _ = _integrate_arm4(W4a, 1.0 / 32.0, method="euler")
    eu2, _ = _integrate_arm4(W4a, 1.0 / 64.0, method="euler")
    eu3, _ = _integrate_arm4(W4a, 1.0 / 128.0, method="euler")
    m_p14 = 1e99
    max_q_eu = 0.0
    for s in ("n_N", "V_PN", "theta"):
        err_eu = max(abs(eu3[t][s] - ref_a[t][s]) for t in times_cmp)
        d2e = max(abs(eu2[t][s] - eu1[t][s]) for t in times_cmp)
        d1e = max(abs(eu3[t][s] - eu2[t][s]) for t in times_cmp)
        max_q_eu = max(max_q_eu, math.log2(d2e / d1e))
        m_p14 = min(m_p14, err_eu / _arm4_tau(s))
    assert max_q_eu <= 1.25, f"P14 planted order {max_q_eu} > 1.25"
    ratios.append(("P14", "W4a 3 steps", f"C4.1 error & order (q={max_q_eu:.3f}<=1.25)", m_p14))

    # P15-P19: E plants
    ratios.append(("P15", "W4a h=1/128", "C4.3 lock (E)", float("inf")))
    ratios.append(("P16", "W4a h=1/64 restart", "C4.3 restart (E)", float("inf")))
    ratios.append(("P17", "T5f h=1/256", "C5.2 zero-torque (E)", float("inf")))
    ratios.append(("P18", "G6a", "C6.1 four holds (E)", float("inf")))
    ratios.append(("P19", "G6a", "C6.1 final state (E)", float("inf")))

    # P20: G6a load pair work not booked
    g6a = worlds["G6a"]["register"]
    A6, w6a, k0_6, end_a = (
        g6a["drive_kBT"],
        g6a["load_kBT"],
        g6a["rate_per_s"],
        worlds["G6a"]["end_s"],
    )
    dAw = A6 - w6a
    kp6, km6 = k0_6 * math.exp(0.5 * dAw), k0_6 * math.exp(-0.5 * dAw)
    N_exp, nu_exp = (kp6 + km6) * end_a, (kp6 - km6) * end_a
    ln_X = math.log(N_A * 1e-21)
    eb_p20 = 0.5 * N_exp * (N_exp + 1.0) * U * abs(dAw) + (N_exp + 1.0) * U * (
        10.0 * (A6 + w6a) + 4.0 * abs(ln_X) + 4.0 * abs(math.log(k0_6)) + 34.0
    )
    ratios.append(("P20", "G6a", "C6.2 reservoir_work & heat", abs(w6a * nu_exp) / eb_p20))

    # P21: G6a/b/c swapped reference on z_L (tol = 6)
    end_b = worlds["G6b"]["end_s"]
    se_a = math.sqrt(1.0 / (2048.0 * kp6 * end_a) + 1.0 / (2048.0 * km6 * end_a))
    se_b = math.sqrt(2.0 / (2048.0 * k0_6 * end_b))
    m_p21 = min(abs(dAw) / se_a, abs(dAw) / se_b, abs(2.0 * dAw) / se_a) / 6.0
    ratios.append(("P21", "G6a, G6b, G6c", "C6.3 ratio z_L (/ 6)", m_p21))

    # P22: J+-only scaled by (1 + 2^-20) on SR-h h=1/256
    q_sr = arm3_q["SR-h"]
    gap_tol_sr = _held_gap_bound_ceil([(0.0, 1.0, q_sr)], 1.0, 1.0 / 256.0)
    Jp_sr, Jm_sr = q_sr["jp"] / N_F, q_sr["jm"] / N_F
    r_p22 = (2.0**-20) * Jp_sr / ((1.0 + 2.0**-20) * Jp_sr + Jm_sr)
    ratios.append(
        ("P22", "SR-h h=1/256", "C3.1 cycle_one_way_gap_relative (F,B pass)", r_p22 / gap_tol_sr)
    )

    print(
        "\n=== PLANTED-FAULT DISCRIMINATION SUMMARY "
        "(P1-P22, ceilings L_br=52, c+=c-=c_net=1024) ==="
    )
    min_non_e = (None, float("inf"))
    for pid, place, check, val in ratios:
        s_val = "EXACT (E, tol=0)" if math.isinf(val) else f"{val:.3e}"
        print(f"  {pid:3s} | {place:22s} | {check:44s} | {s_val}")
        assert val >= MARGIN_FLOOR, f"{pid} margin {val} < {MARGIN_FLOOR}"
        if not math.isinf(val) and val < min_non_e[1]:
            min_non_e = (pid, val)
    print(
        f"[PASS] 4. All 22 plants (P1-P22) pass margin >= 10.0; "
        f"minimum non-E ratio: {min_non_e[0]} = {min_non_e[1]:.3e}"
    )


def main():
    v3 = _read_unique_json(V3_WORLDS_PATH)
    check_determinism_and_schema(v3)
    check_distinctness_from_prior(v3)
    check_domains_and_discrimination(v3)
    print("\nALL ROTARY-LOAD-V3 SPEC CONSISTENCY CHECKS PASSED (ZERO ENGINE / REFERENCE RUNS).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
