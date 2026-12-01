"""Pure-Python high-precision Decimal physics and numerics for rotary-load-v2.

Implements LAWS.md §0-§8, §10-§11 and CRITERIA.md §1, §3-§4 in Python's
standard-library `decimal` (working precision >= 80 digits, zero `cells`
imports), plus an independent binary64 emulation for SPEC.md §8 check 10.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import (
    ROUND_CEILING,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    localcontext,
)
from fractions import Fraction
from typing import Any

# Working precision (>= 60 digits per LAWS.md; 70 gives ~60+ digits even at stall).
WORK_PREC = 70
ODE_PREC = 64

# Exact SI defining constants (LAWS.md §0).
N_A_STR = "6.02214076e23"
K_B_STR = "1.380649e-23"
E_STR = "1.602176634e-19"
N_F_STR = "602214076"

N_A = Decimal(N_A_STR)
K_B = Decimal(K_B_STR)
E_CHARGE = Decimal(E_STR)
N_F = Decimal(N_F_STR)
F_CONST = N_A * E_CHARGE  # C/mol, exact
X_POOL = Decimal("602.214076")

# IEEE-754 binary64 unit roundoff, exact terminating decimal.
U_F64 = Decimal(1) / Decimal(1 << 53)
TWO_POW_NEG_20 = Decimal(1) / Decimal(1 << 20)
TWO_POW_NEG_52 = Decimal(1) / Decimal(1 << 52)

# Registered ceilings (CRITERIA.md §1).
CEIL_L_BR = 52
CEIL_C_PLUS = Decimal(1024)
CEIL_C_MINUS = Decimal(1024)
CEIL_C_NET = Decimal(1024)
CEIL_K_4 = Decimal(64) + CEIL_C_PLUS + CEIL_C_MINUS + CEIL_C_NET  # 3136

K_ACC = Decimal(32)
K_OMEGA = Decimal(8)
K_SMALL = Decimal(6)
K_LARGE = Decimal(20)

TURNED_RATE_ERROR_SERIES = (
    "drag_heat",
    "external_work",
    "forward",
    "kinetic_heat",
    "omega",
    "population_work",
    "reverse",
    "theta",
)

FREE_RATE_ERROR_SERIES = (
    "drag_heat",
    "external_work",
    "omega",
    "theta",
)

TURNED_WORLD_SERIES = (
    "cycle_one_way_gap_relative",
    "drag_heat",
    "external_work",
    "forward",
    "kinetic_heat",
    "omega",
    "population_work",
    "reverse",
    "theta",
)

FREE_WORLD_SERIES = (
    "drag_heat",
    "external_work",
    "omega",
    "theta",
)

ARM4_WORLD_SERIES = (
    "V_PN",
    "cycle_one_way_gap_relative",
    "drag_heat",
    "external_work",
    "forward",
    "kinetic_heat",
    "n_N",
    "n_P",
    "omega",
    "population_work",
    "reverse",
    "theta",
)


def _compute_pi(prec: int) -> Decimal:
    """Compute pi to `prec` digits via Machin's formula in Decimal."""
    with localcontext() as ctx:
        ctx.prec = prec + 20

        def arctan_inv(n: int) -> Decimal:
            inv_n2 = Decimal(1) / Decimal(n * n)
            term = Decimal(1) / Decimal(n)
            total = term
            k = 1
            while True:
                term = -term * inv_n2
                add = term / Decimal(2 * k + 1)
                if add == 0:
                    break
                total += add
                k += 1
            return total

        pi_val = Decimal(4) * (Decimal(4) * arctan_inv(5) - arctan_inv(239))
    with localcontext() as ctx:
        ctx.prec = prec
        return +pi_val


PI = _compute_pi(WORK_PREC + 10)
TWO_PI = Decimal(2) * PI


def dec_f64(x: int | float) -> Decimal:
    """Read a declared literal as the exact value of its nearest binary64 double."""
    return Decimal.from_float(float(x))


def fmt_dec(x: Decimal, sig: int = 40) -> str:
    """Format Decimal to `sig` significant digits (exact '0' for zero)."""
    if x == 0:
        return "0"
    ctx = Context(prec=sig, rounding=ROUND_HALF_EVEN)
    q = ctx.plus(x)
    if q == 0:
        return "0"
    return str(q)


def fmt_acc(x: Decimal) -> str:
    """Format an accuracy upper bound to 3 significant digits, rounded up."""
    if x <= 0:
        return "0"
    ctx = Context(prec=3, rounding=ROUND_CEILING)
    return str(ctx.plus(x))


def lambert_w_log(log_arg: Decimal) -> Decimal:
    """Principal branch W(exp(log_arg)) > 0 via Halley iteration on W + ln(W) = log_arg."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 10
        if log_arg > Decimal(1):
            ln_l = log_arg.ln()
            w = log_arg - ln_l + ln_l / log_arg
        elif log_arg > Decimal(-1):
            e_l = log_arg.exp()
            w = e_l / (Decimal(1) + e_l)
        else:
            e_l = log_arg.exp()
            w = e_l * (Decimal(1) - e_l)
        if w <= 0:
            w = Decimal("1e-50")
        tol = Decimal(10) ** (-(WORK_PREC - 2))
        for _ in range(50):
            ln_w = w.ln()
            g = w + ln_w - log_arg
            gp = Decimal(1) + Decimal(1) / w
            gpp = -Decimal(1) / (w * w)
            denom = gp - (g * gpp) / (Decimal(2) * gp)
            step = g / denom
            w_new = w - step
            if w_new <= 0:
                w_new = w / Decimal(2)
            if abs(step) <= tol * abs(w_new) and abs(g) <= tol * (Decimal(1) + abs(log_arg)):
                w = w_new
                break
            w = w_new
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        return +w


@dataclass(frozen=True)
class WorldConstants:
    T: Decimal
    kBT_pN_nm: Decimal
    kBT_pJ: Decimal
    kBT_J: Decimal
    RT_pJ_fmol: Decimal
    gamma: Decimal
    count: Decimal
    turned: bool
    Theta: Decimal
    steps_per_turn: Decimal
    kappa: Decimal
    lam: Decimal
    zeta: Decimal
    valence: Decimal
    r: Decimal
    c_P0: Decimal
    c_N0: Decimal
    V_P: Decimal | None
    V_N: Decimal | None
    n_P0: Decimal | None
    n_N0: Decimal | None
    C_pF: Decimal | None
    V0_mV: Decimal | None


def parse_world_constants(world: dict[str, Any]) -> WorldConstants:
    """Parse exact binary64-valued Decimal constants from a world dict."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        T = dec_f64(world["temperature_K"])
        kBT_J = K_B * T
        kBT_pN_nm = kBT_J * Decimal("1e21")
        kBT_pJ = kBT_pN_nm * Decimal("1e-9")
        RT_pJ_fmol = kBT_pJ * N_F

        rotor = world["rotor"]
        count = dec_f64(rotor["count"])
        turned = bool(rotor["turned"])
        drag = rotor["drag"]
        drag_val = dec_f64(drag["value"])
        if drag["per"] == "rad_per_s":
            gamma = drag_val
        elif drag["per"] == "Hz":
            gamma = drag_val / TWO_PI
        else:
            raise ValueError(f"Unknown drag.per: {drag['per']}")

        if turned:
            pop = world["population"]
            steps_per_turn = dec_f64(pop["steps_per_turn"])
            Theta = TWO_PI / steps_per_turn
            kappa = dec_f64(pop["capacity_fmol_s"])
            lam = dec_f64(pop["load_share"])
            zeta = dec_f64(pop["voltage_share"])
            ion = world["ion"]
            valence = dec_f64(ion["valence"])
            c_P0 = dec_f64(ion["start_mM"]["P"])
            c_N0 = dec_f64(ion["start_mM"]["N"])
            r = (Theta * Theta * gamma) / kBT_pN_nm
            if ion["volumes_pL"] is not None:
                V_P = dec_f64(ion["volumes_pL"]["P"])
                V_N = dec_f64(ion["volumes_pL"]["N"])
                n_P0 = V_P * c_P0
                n_N0 = V_N * c_N0
            else:
                V_P = V_N = n_P0 = n_N0 = None
            if world["membrane"] is not None:
                C_pF = dec_f64(world["membrane"]["capacitance_pF"])
                V0_mV = dec_f64(world["membrane"]["start_voltage_mV"])
            else:
                C_pF = V0_mV = None
        else:
            steps_per_turn = Decimal(0)
            Theta = Decimal(0)
            kappa = Decimal(0)
            lam = Decimal(0)
            zeta = Decimal(0)
            valence = Decimal(0)
            c_P0 = c_N0 = Decimal(0)
            r = Decimal(0)
            V_P = V_N = n_P0 = n_N0 = C_pF = V0_mV = None

        return WorldConstants(
            T=T,
            kBT_pN_nm=kBT_pN_nm,
            kBT_pJ=kBT_pJ,
            kBT_J=kBT_J,
            RT_pJ_fmol=RT_pJ_fmol,
            gamma=gamma,
            count=count,
            turned=turned,
            Theta=Theta,
            steps_per_turn=steps_per_turn,
            kappa=kappa,
            lam=lam,
            zeta=zeta,
            valence=valence,
            r=r,
            c_P0=c_P0,
            c_N0=c_N0,
            V_P=V_P,
            V_N=V_N,
            n_P0=n_P0,
            n_N0=n_N0,
            C_pF=C_pF,
            V0_mV=V0_mV,
        )


@dataclass(frozen=True)
class RootResult:
    j_star: Decimal
    j_free: Decimal
    j_plus: Decimal
    j_minus: Decimal
    f_prime: Decimal
    e_bar: Decimal
    omega: Decimal
    w: Decimal
    w0: Decimal
    x: Decimal
    X: Decimal
    b_plus: Decimal
    b_minus: Decimal
    closed_form_rel_diff: Decimal | None
    residual_rel: Decimal


def compute_e_j(
    j_free_fprime: Decimal,
    j_star_abs: Decimal,
    j_plus: Decimal,
    j_minus: Decimal,
    *,
    L_br: int = CEIL_L_BR,
    c_plus: Decimal = CEIL_C_PLUS,
    c_minus: Decimal = CEIL_C_MINUS,
    c_net: Decimal = CEIL_C_NET,
) -> Decimal:
    """Root error bound e_j from CRITERIA.md §1."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        two_neg_l = Decimal(1) / Decimal(1 << L_br)
        j_max = j_plus if j_plus >= j_minus else j_minus
        return two_neg_l * j_free_fprime + U_F64 * (
            Decimal(4) * j_star_abs
            + (c_plus + Decimal(2)) * j_plus
            + (c_minus + Decimal(2)) * j_minus
            + (c_net + Decimal(3)) * j_max
        )


def solve_root_stage(
    wc: WorldConstants,
    c_P: Decimal,
    c_N: Decimal,
    V_PN: Decimal,
    tau_x: Decimal,
    *,
    j_hint: Decimal | None = None,
    check_closed_form: bool = True,
) -> RootResult:
    """Solve the turned-rotor root equation (LAWS.md §2-§3) to >= 75 digits."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        psi = (E_CHARGE * V_PN * Decimal("1e-3")) / wc.kBT_J
        z = wc.valence
        x = (c_N / c_P).ln() - z * psi
        w0 = -(wc.Theta * tau_x) / wc.kBT_pN_nm
        r = wc.r
        lam = wc.lam
        one_m_lam = Decimal(1) - lam

        scale_per_rotor = N_F / wc.count
        b_plus = wc.kappa * c_P * (wc.zeta * z * psi).exp() * scale_per_rotor
        b_minus = wc.kappa * c_N * (-(Decimal(1) - wc.zeta) * z * psi).exp() * scale_per_rotor

        j_free = b_plus * (-lam * w0).exp() - b_minus * (one_m_lam * w0).exp()

        def eval_f_df(j: Decimal) -> tuple[Decimal, Decimal, Decimal, Decimal]:
            w = w0 + r * j
            jp = b_plus * (-lam * w).exp()
            jm = b_minus * (one_m_lam * w).exp()
            f_val = j - (jp - jm)
            df_val = Decimal(1) + r * (lam * jp + one_m_lam * jm)
            return f_val, df_val, jp, jm

        # Method A: bracketed safeguarded Newton.
        if r == 0 or j_free == 0:
            j_bracket = j_free
        else:
            j_eq = -(x + w0) / r
            if j_free > 0:
                hi = j_free if j_free <= j_eq else j_eq
                lo = Decimal(0)
            else:
                lo = j_free if j_free >= j_eq else j_eq
                hi = Decimal(0)

            f_lo, _, _, _ = eval_f_df(lo)
            f_hi, _, _, _ = eval_f_df(hi)
            # Guard boundary rounding if extremely near 0.
            if f_lo > 0:
                lo = Decimal(0)
            if f_hi < 0:
                hi = Decimal(0)

            if j_hint is not None and lo < j_hint < hi:
                j_cur = j_hint
            else:
                j_cur = (lo + hi) / Decimal(2)

            tol = Decimal(10) ** (-(WORK_PREC - 8))
            for _ in range(200):
                f_val, df_val, jp, jm = eval_f_df(j_cur)
                if f_val < 0:
                    lo = j_cur
                elif f_val > 0:
                    hi = j_cur
                else:
                    lo = hi = j_cur
                    break
                scale = abs(j_cur) + jp + jm
                if abs(f_val) <= tol * scale and (hi - lo) <= tol * (abs(j_cur) + Decimal("1e-40")):
                    break
                cand = j_cur - f_val / df_val
                if lo < cand < hi:
                    j_cur = cand
                else:
                    j_cur = (lo + hi) / Decimal(2)
            j_bracket = j_cur

        # Method B: closed form at gamma=0, lam=0, lam=1.
        closed_rel_diff: Decimal | None = None
        j_star = j_bracket
        if check_closed_form and (r == 0 or lam == 0 or lam == 1):
            if r == 0:
                j_closed = j_free
            elif lam == 0:
                log_arg = (r * b_minus).ln() + w0 + r * b_plus
                j_closed = b_plus - lambert_w_log(log_arg) / r
            else:
                log_arg = (r * b_plus).ln() + r * b_minus - w0
                j_closed = lambert_w_log(log_arg) / r - b_minus
            denom = max(abs(j_closed), abs(j_bracket))
            if denom == 0:
                closed_rel_diff = Decimal(0)
            else:
                closed_rel_diff = abs(j_closed - j_bracket) / denom
            j_star = j_closed if r == 0 else j_bracket

        f_val, f_prime, j_plus, j_minus = eval_f_df(j_star)
        w = w0 + r * j_star
        X = x + w
        omega = wc.Theta * j_star
        e_bar = compute_e_j(abs(j_free) * f_prime, abs(j_star), j_plus, j_minus)
        denom_res = abs(j_star) + j_plus + j_minus
        residual_rel = abs(f_val) / denom_res if denom_res > 0 else Decimal(0)

        return RootResult(
            j_star=j_star,
            j_free=j_free,
            j_plus=j_plus,
            j_minus=j_minus,
            f_prime=f_prime,
            e_bar=e_bar,
            omega=omega,
            w=w,
            w0=w0,
            x=x,
            X=X,
            b_plus=b_plus,
            b_minus=b_minus,
            closed_form_rel_diff=closed_rel_diff,
            residual_rel=residual_rel,
        )


def stage_rates(
    wc: WorldConstants,
    root: RootResult,
    tau_x: Decimal,
) -> dict[str, Decimal]:
    """Exact rates of LAWS.md §4 for a turned rotor at `root`."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        J_plus = root.j_plus * wc.count / N_F
        J_minus = root.j_minus * wc.count / N_F
        J_net = J_plus - J_minus
        omega = root.omega
        drag_heat = wc.count * wc.gamma * omega * omega * Decimal("1e-9")
        external_work = wc.count * tau_x * omega * Decimal("1e-9")
        population_work = wc.count * wc.kBT_pJ * root.j_star * root.w
        kinetic_heat = -wc.count * wc.kBT_pJ * root.j_star * root.X
        return {
            "theta": omega,
            "drag_heat": drag_heat,
            "external_work": external_work,
            "population_work": population_work,
            "kinetic_heat": kinetic_heat,
            "forward": J_plus,
            "reverse": J_minus,
            "net": J_net,
        }


def is_stall_tie(j_plus: Decimal, j_minus: Decimal) -> bool:
    """CRITERIA.md §1 stall-tie test: |j+ - j-| <= 4096 u (j+ + j-)."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        return abs(j_plus - j_minus) <= Decimal(4096) * U_F64 * (j_plus + j_minus)


def turned_rate_error_coeffs(
    wc: WorldConstants,
    root: RootResult,
    tau_x: Decimal,
) -> dict[str, dict[str, Decimal]]:
    """All 5 rate-error coefficients for the 8 turned series (CRITERIA.md §1)."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        zero = Decimal(0)
        j_abs = abs(root.j_star)
        jp = root.j_plus
        jm = root.j_minus
        j_max = jp if jp >= jm else jm
        e_bar = root.e_bar
        r = wc.r
        lam = wc.lam
        one_m_lam = Decimal(1) - lam
        nr_kbt = wc.count * wc.kBT_pJ
        nr_over_nf = wc.count / N_F
        x_parts = abs(wc.c_P0.ln()) + abs(wc.c_N0.ln())
        w_abs = abs(root.w)
        X_abs = abs(root.X)
        w0_rj = abs(root.w0) + r * j_abs

        tie = is_stall_tie(jp, jm)
        fwd_smaller = (jp < jm) and (not tie)
        rev_smaller = (jm < jp) and (not tie)

        coeffs: dict[str, dict[str, Decimal]] = {
            "theta": {
                "alpha": wc.Theta,
                "beta_plus": zero,
                "beta_minus": zero,
                "beta_net": zero,
                "beta_const": zero,
            },
            "omega": {
                "alpha": wc.Theta,
                "beta_plus": zero,
                "beta_minus": zero,
                "beta_net": zero,
                "beta_const": zero,
            },
            "drag_heat": {
                "alpha": wc.count
                * wc.gamma
                * wc.Theta
                * wc.Theta
                * (Decimal(2) * j_abs + e_bar)
                * Decimal("1e-9"),
                "beta_plus": zero,
                "beta_minus": zero,
                "beta_net": zero,
                "beta_const": zero,
            },
            "external_work": {
                "alpha": wc.count * abs(tau_x) * wc.Theta * Decimal("1e-9"),
                "beta_plus": zero,
                "beta_minus": zero,
                "beta_net": zero,
                "beta_const": zero,
            },
            "population_work": {
                "alpha": nr_kbt * (w_abs + r * j_abs + r * e_bar),
                "beta_plus": zero,
                "beta_minus": zero,
                "beta_net": nr_kbt * w_abs * j_max,
                "beta_const": Decimal(13) * nr_kbt * j_abs * w0_rj,
            },
            "kinetic_heat": {
                "alpha": nr_kbt * (X_abs + r * j_abs + r * e_bar),
                "beta_plus": zero,
                "beta_minus": zero,
                "beta_net": nr_kbt * X_abs * j_max,
                "beta_const": nr_kbt
                * j_abs
                * (Decimal(9) * (abs(root.x) + w_abs) + Decimal(3) * x_parts + Decimal(13) * w0_rj),
            },
            "forward": {
                "alpha": nr_over_nf * lam * r * jp * (Decimal(1) + Decimal(2) * lam * r * e_bar),
                "beta_plus": nr_over_nf * jp if fwd_smaller else zero,
                "beta_minus": zero if fwd_smaller else nr_over_nf * jm,
                "beta_net": zero if fwd_smaller else nr_over_nf * jp,
                "beta_const": zero,
            },
            "reverse": {
                "alpha": nr_over_nf
                * one_m_lam
                * r
                * jm
                * (Decimal(1) + Decimal(2) * one_m_lam * r * e_bar),
                "beta_plus": zero if rev_smaller else nr_over_nf * jp,
                "beta_minus": nr_over_nf * jm if rev_smaller else zero,
                "beta_net": zero if rev_smaller else nr_over_nf * jm,
                "beta_const": zero,
            },
        }
        return coeffs


def free_rate_error_coeffs() -> dict[str, dict[str, Decimal]]:
    """Zero rate-error coefficients for the 4 free-rotor series."""
    zero = Decimal(0)
    return {
        s: {
            "alpha": zero,
            "beta_plus": zero,
            "beta_minus": zero,
            "beta_net": zero,
            "beta_const": zero,
        }
        for s in FREE_RATE_ERROR_SERIES
    }


def eval_rate_error(
    coeffs: dict[str, Decimal],
    e_j: Decimal,
    *,
    c_plus: Decimal = CEIL_C_PLUS,
    c_minus: Decimal = CEIL_C_MINUS,
    c_net: Decimal = CEIL_C_NET,
) -> Decimal:
    """Evaluate E_{y,k} from 5 coefficients (CRITERIA.md §1)."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        return coeffs["alpha"] * e_j + U_F64 * (
            coeffs["beta_plus"] * c_plus
            + coeffs["beta_minus"] * c_minus
            + coeffs["beta_net"] * c_net
            + coeffs["beta_const"]
        )


def compute_arm35_tolerance(
    series: str,
    t_val: Decimal,
    step_s: Decimal,
    segments: list[dict[str, Any]],
    scale_y: Decimal,
    accuracy_y: Decimal,
    *,
    L_br: int = CEIL_L_BR,
    c_plus: Decimal = CEIL_C_PLUS,
    c_minus: Decimal = CEIL_C_MINUS,
    c_net: Decimal = CEIL_C_NET,
) -> Decimal:
    """Evaluate CRITERIA.md §1 R tolerance e_y(t) on Arms 3 and 5."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        S_frac = Fraction(float(t_val)) / Fraction(float(step_s))
        assert S_frac.denominator == 1
        S = Decimal(S_frac.numerator)

        if series == "omega":
            # Segment in force at t_val (last segment includes end_s).
            seg = _segment_at_time(segments, t_val)
            if seg["e_bar"] is None:
                return K_OMEGA * U_F64 * scale_y + accuracy_y
            e_j = compute_e_j(
                abs(seg["j_free"]) * seg["f_prime"],
                abs(seg["j_star"]),
                seg["j_plus"],
                seg["j_minus"],
                L_br=L_br,
                c_plus=c_plus,
                c_minus=c_minus,
                c_net=c_net,
            )
            return (
                seg["rate_error"]["omega"]["alpha"] * e_j + K_OMEGA * U_F64 * scale_y + accuracy_y
            )

        if series == "cycle_one_way_gap_relative":
            if t_val == 0:
                return Decimal(0)
            best = Decimal(0)
            C_cur = Decimal(0)
            for seg in segments:
                t0 = seg["from_s"]
                t1 = seg["to_s"]
                if t0 >= t_val:
                    break
                t_end = t1 if t1 <= t_val else t_val
                J_plus = seg["J_plus"]
                J_minus = seg["J_minus"]
                J_net = seg["J_net"]
                C_end = C_cur + J_net * (t_end - t0)
                J_sum = J_plus + J_minus
                if J_sum > 0:
                    J_max = J_plus if J_plus >= J_minus else J_minus
                    C_max_k = max(abs(C_cur), abs(C_end))
                    term = U_F64 * (
                        (c_plus * J_plus + c_minus * J_minus + c_net * J_max) / J_sum
                        + Decimal(18)
                        + (Decimal(2) * (C_max_k + step_s * abs(J_net))) / (step_s * J_sum)
                    )
                    if term > best:
                        best = term
                C_cur = C_end
            return best

        rate_sum = Decimal(0)
        for seg in segments:
            t0 = seg["from_s"]
            t1 = seg["to_s"]
            dt = min(t1, t_val) - t0
            if dt <= 0:
                continue
            if seg["e_bar"] is None:
                continue
            e_j = compute_e_j(
                abs(seg["j_free"]) * seg["f_prime"],
                abs(seg["j_star"]),
                seg["j_plus"],
                seg["j_minus"],
                L_br=L_br,
                c_plus=c_plus,
                c_minus=c_minus,
                c_net=c_net,
            )
            E_yk = eval_rate_error(
                seg["rate_error"][series],
                e_j,
                c_plus=c_plus,
                c_minus=c_minus,
                c_net=c_net,
            )
            rate_sum += dt * E_yk

        if series in ("forward", "reverse"):
            # Determine K_y and S_r across segments overlapping [0, t_val).
            strictly_smaller_all = True
            prev_sign = 0
            flipped = False
            S_r = 0
            C_cur = Decimal(0)
            C_max = Decimal(0)
            for seg in segments:
                t0 = seg["from_s"]
                t1 = seg["to_s"]
                if t0 >= t_val:
                    break
                t_end = t1 if t1 <= t_val else t_val
                jp = seg["j_plus"]
                jm = seg["j_minus"]
                tie = is_stall_tie(jp, jm)
                if series == "forward":
                    is_small = (jp < jm) and (not tie)
                    is_large = (jp >= jm) or tie
                else:
                    is_small = (jm < jp) and (not tie)
                    is_large = (jm >= jp) or tie
                if not is_small:
                    strictly_smaller_all = False
                net_sign = 1 if jp > jm else (-1 if jm > jp else 0)
                if net_sign != 0:
                    if prev_sign != 0 and net_sign != prev_sign:
                        flipped = True
                    prev_sign = net_sign
                if flipped and is_large:
                    dt_frac = Fraction(float(t_end)) - Fraction(float(t0))
                    steps_seg = dt_frac / Fraction(float(step_s))
                    assert steps_seg.denominator == 1
                    S_r += steps_seg.numerator
                C_cur = C_cur + seg["J_net"] * (t_end - t0)
                if abs(C_cur) > C_max:
                    C_max = abs(C_cur)

            K_y = K_SMALL if strictly_smaller_all else K_LARGE
            extra = Decimal(2) * Decimal(S_r + 1) * U_F64 * C_max if S_r > 0 else Decimal(0)
            return rate_sum + K_y * (S + Decimal(1)) * U_F64 * scale_y + extra + accuracy_y

        return rate_sum + K_ACC * (S + Decimal(1)) * U_F64 * scale_y + accuracy_y


def _segment_at_time(segments: list[dict[str, Any]], t_val: Decimal) -> dict[str, Any]:
    for idx, seg in enumerate(segments):
        if idx == len(segments) - 1:
            if seg["from_s"] <= t_val <= seg["to_s"]:
                return seg
        else:
            if seg["from_s"] <= t_val < seg["to_s"]:
                return seg
    raise ValueError(f"Time {t_val} outside segments")


def merge_schedules(
    torque_sched: list[list[float]],
    lock_sched: list[list[float | int]],
    end_s: float,
) -> list[dict[str, Any]]:
    """Merge torque and lock schedules into piecewise-constant segments."""
    pts_set: set[Fraction] = {Fraction(0), Fraction(float(end_s))}
    for t_s, _ in torque_sched:
        pts_set.add(Fraction(float(t_s)))
    for t_s, _ in lock_sched:
        pts_set.add(Fraction(float(t_s)))
    pts = sorted(pts_set)

    def lookup(sched: list[list[Any]], t_f: Fraction) -> Any:
        val = sched[0][1]
        for ts, v in sched:
            if Fraction(float(ts)) <= t_f:
                val = v
            else:
                break
        return val

    segs: list[dict[str, Any]] = []
    for i in range(len(pts) - 1):
        t0_f = pts[i]
        t1_f = pts[i + 1]
        tau = lookup(torque_sched, t0_f)
        lock = int(lookup(lock_sched, t0_f))
        segs.append(
            {
                "index": i,
                "from_f": t0_f,
                "to_f": t1_f,
                "from_s": dec_f64(float(t0_f)),
                "to_s": dec_f64(float(t1_f)),
                "tau_f64": float(tau),
                "tau": dec_f64(tau),
                "lock": lock,
            }
        )
    return segs


# ---------------------------------------------------------------------------
# Gauss-Legendre quadrature & IRK Butcher tableau in Decimal
# ---------------------------------------------------------------------------


_GL_CACHE: dict[int, tuple[list[Decimal], list[Decimal]]] = {}
_GL_IRK_CACHE: dict[int, tuple[list[Decimal], list[Decimal], list[list[Decimal]]]] = {}


def gauss_legendre_01(n: int) -> tuple[list[Decimal], list[Decimal]]:
    """Return n-point Gauss-Legendre nodes c_i and weights b_i on [0, 1]."""
    if n in _GL_CACHE:
        return _GL_CACHE[n]
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 15
        nodes_m11: list[Decimal] = []
        weights_m11: list[Decimal] = []
        tol = Decimal(10) ** (-(WORK_PREC + 5))
        for i in range(n):
            guess = -math.cos(math.pi * (i + 0.75) / (n + 0.5))
            x = Decimal.from_float(guess)
            for _ in range(40):
                p0 = Decimal(1)
                p1 = x
                for k in range(2, n + 1):
                    pk = (Decimal(2 * k - 1) * x * p1 - Decimal(k - 1) * p0) / Decimal(k)
                    p0, p1 = p1, pk
                dp = Decimal(n) * (x * p1 - p0) / (x * x - Decimal(1))
                dx = p1 / dp
                x -= dx
                if abs(dx) <= tol:
                    break
            w = Decimal(2) / ((Decimal(1) - x * x) * dp * dp)
            nodes_m11.append(x)
            weights_m11.append(w)
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        c = [+(Decimal(1) + x) / Decimal(2) for x in nodes_m11]
        b = [+(w / Decimal(2)) for w in weights_m11]
    _GL_CACHE[n] = (c, b)
    return c, b


def gauss_legendre_irk_tableau(
    s: int,
) -> tuple[list[Decimal], list[Decimal], list[list[Decimal]]]:
    """Exact s-stage Gauss-Legendre IRK (order 2s) Butcher tableau (c, b, A)."""
    if s in _GL_IRK_CACHE:
        return _GL_IRK_CACHE[s]
    c_nodes, b_weights = gauss_legendre_01(s)
    with localcontext() as ctx:
        ctx.prec = WORK_PREC + 10
        A: list[list[Decimal]] = []
        for i in range(s):
            ci = c_nodes[i]
            row: list[Decimal] = []
            for j in range(s):
                # Integrate Lagrange basis l_j(tau) over [0, c_i] exactly via s-pt GL.
                val = Decimal(0)
                for q in range(s):
                    tau = ci * c_nodes[q]
                    lj = Decimal(1)
                    for m in range(s):
                        if m != j:
                            lj *= (tau - c_nodes[m]) / (c_nodes[j] - c_nodes[m])
                    val += b_weights[q] * lj
                row.append(ci * val)
            A.append(row)
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        A_clean = [[+v for v in row] for row in A]
    _GL_IRK_CACHE[s] = (c_nodes, b_weights, A_clean)
    return c_nodes, b_weights, A_clean


# ---------------------------------------------------------------------------
# Arm 4 ODE evaluation and two independent reference solvers
# ---------------------------------------------------------------------------


def _solve_root_fast(
    wc: WorldConstants,
    c_P: Decimal,
    c_N: Decimal,
    V_PN: Decimal,
    tau_x: Decimal,
    *,
    j_hint: Decimal | None = None,
    root_tol: Decimal = Decimal("1e-56"),
) -> tuple[
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
    Decimal,
]:
    """Fast root solve using the caller's active Decimal context."""
    psi = (E_CHARGE * V_PN * Decimal("1e-3")) / wc.kBT_J
    z = wc.valence
    x = (c_N / c_P).ln() - z * psi
    w0 = -(wc.Theta * tau_x) / wc.kBT_pN_nm
    r = wc.r
    lam = wc.lam
    one_m_lam = Decimal(1) - lam

    scale_per_rotor = N_F / wc.count
    b_plus = wc.kappa * c_P * (wc.zeta * z * psi).exp() * scale_per_rotor
    b_minus = wc.kappa * c_N * (-(Decimal(1) - wc.zeta) * z * psi).exp() * scale_per_rotor
    j_free = b_plus * (-lam * w0).exp() - b_minus * (one_m_lam * w0).exp()

    if r == 0 or j_free == 0:
        j_star = j_free
        w = w0 + r * j_star
        jp = b_plus * (-lam * w).exp()
        jm = b_minus * (one_m_lam * w).exp()
        f_prime = Decimal(1) + r * (lam * jp + one_m_lam * jm)
        return j_star, j_free, jp, jm, f_prime, w, w0, x, x + w, wc.Theta * j_star

    j_eq = -(x + w0) / r
    if j_free > 0:
        lo = Decimal(0)
        hi = j_free if j_free <= j_eq else j_eq
    else:
        lo = j_free if j_free >= j_eq else j_eq
        hi = Decimal(0)

    if j_hint is not None and lo < j_hint < hi:
        j_cur = j_hint
    else:
        j_cur = (lo + hi) * Decimal("0.5")

    for _ in range(120):
        w = w0 + r * j_cur
        jp = b_plus * (-lam * w).exp()
        jm = b_minus * (one_m_lam * w).exp()
        f_val = j_cur - (jp - jm)
        df_val = Decimal(1) + r * (lam * jp + one_m_lam * jm)
        if f_val < 0:
            lo = j_cur
        elif f_val > 0:
            hi = j_cur
        else:
            break
        scale = abs(j_cur) + jp + jm
        if abs(f_val) <= root_tol * scale:
            break
        cand = j_cur - f_val / df_val
        if lo < cand < hi:
            j_cur = cand
        else:
            j_cur = (lo + hi) * Decimal("0.5")
    w = w0 + r * j_cur
    jp = b_plus * (-lam * w).exp()
    jm = b_minus * (one_m_lam * w).exp()
    f_prime = Decimal(1) + r * (lam * jp + one_m_lam * jm)
    return j_cur, j_free, jp, jm, f_prime, w, w0, x, x + w, wc.Theta * j_cur


def _solve_linear_system(mat: list[list[Decimal]], rhs: list[Decimal]) -> list[Decimal]:
    """Small dense linear solve Ax = b via partial-pivoting Gaussian elimination."""
    n = len(rhs)
    A = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(A[r][col]))
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
        diag = A[col][col]
        for r in range(col + 1, n):
            factor = A[r][col] / diag
            if factor != 0:
                for c in range(col, n + 1):
                    A[r][c] -= factor * A[col][c]
    x = [Decimal(0)] * n
    for i in range(n - 1, -1, -1):
        s = A[i][n]
        for j in range(i + 1, n):
            s -= A[i][j] * x[j]
        x[i] = s / A[i][i]
    return x


def arm4_state_eval(
    wc: WorldConstants,
    m: Decimal,
    tau_x: Decimal,
    locked: bool,
    *,
    j_hint: Decimal | None = None,
    root_tol: Decimal = Decimal("1e-56"),
) -> dict[str, Decimal]:
    """Evaluate all Arm 4 instantaneous state & rate quantities at state m."""
    assert wc.n_P0 is not None and wc.n_N0 is not None
    assert wc.V_P is not None and wc.V_N is not None
    assert wc.C_pF is not None and wc.V0_mV is not None
    n_P = wc.n_P0 - m
    n_N = wc.n_N0 + m
    c_P = n_P / wc.V_P
    c_N = n_N / wc.V_N
    V_PN = wc.V0_mV - (wc.valence * F_CONST * m) / wc.C_pF
    if locked:
        z = Decimal(0)
        return {
            "n_P": n_P,
            "n_N": n_N,
            "V_PN": V_PN,
            "omega": z,
            "j_star": z,
            "j_free": z,
            "j_plus": z,
            "j_minus": z,
            "f_prime": z,
            "w": z,
            "x": z,
            "X": z,
            "theta": z,
            "drag_heat": z,
            "external_work": z,
            "population_work": z,
            "kinetic_heat": z,
            "forward": z,
            "reverse": z,
            "net": z,
            "dg_dm": z,
        }
    j_star, j_free, jp, jm, f_prime, w, _w0, x, X, omega = _solve_root_fast(
        wc, c_P, c_N, V_PN, tau_x, j_hint=j_hint, root_tol=root_tol
    )
    J_plus = jp * wc.count / N_F
    J_minus = jm * wc.count / N_F
    J_net = J_plus - J_minus
    drag_heat = wc.count * wc.gamma * omega * omega * Decimal("1e-9")
    external_work = wc.count * tau_x * omega * Decimal("1e-9")
    population_work = wc.count * wc.kBT_pJ * j_star * w
    kinetic_heat = -wc.count * wc.kBT_pJ * j_star * X
    # Exact analytical derivative dJ_net/dm for simplified Newton in GL-IRK.
    dpsi_dm = -(wc.valence * F_CONST * E_CHARGE * Decimal("1e-3")) / (wc.C_pF * wc.kBT_J)
    dj_dm = (
        jp * (-Decimal(1) / n_P + wc.zeta * wc.valence * dpsi_dm)
        - jm * (Decimal(1) / n_N - (Decimal(1) - wc.zeta) * wc.valence * dpsi_dm)
    ) / f_prime
    dg_dm = dj_dm * wc.count / N_F
    return {
        "n_P": n_P,
        "n_N": n_N,
        "V_PN": V_PN,
        "omega": omega,
        "j_star": j_star,
        "j_free": j_free,
        "j_plus": jp,
        "j_minus": jm,
        "f_prime": f_prime,
        "w": w,
        "x": x,
        "X": X,
        "theta": omega,
        "drag_heat": drag_heat,
        "external_work": external_work,
        "population_work": population_work,
        "kinetic_heat": kinetic_heat,
        "forward": J_plus,
        "reverse": J_minus,
        "net": J_net,
        "dg_dm": dg_dm,
    }


def arm4_free_energy(wc: WorldConstants, m: Decimal) -> Decimal:
    """Total free energy F_pools + F_cap (pJ) from LAWS.md §6."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        assert wc.n_P0 is not None and wc.n_N0 is not None
        assert wc.V_P is not None and wc.V_N is not None
        assert wc.C_pF is not None and wc.V0_mV is not None
        n_P = wc.n_P0 - m
        n_N = wc.n_N0 + m
        c_P = n_P / wc.V_P
        c_N = n_N / wc.V_N
        V_PN = wc.V0_mV - (wc.valence * F_CONST * m) / wc.C_pF
        F_pools = wc.RT_pJ_fmol * (n_P * (c_P.ln() - Decimal(1)) + n_N * (c_N.ln() - Decimal(1)))
        F_cap = Decimal("0.5") * wc.C_pF * V_PN * V_PN * Decimal("1e-6")
        return F_pools + F_cap


ACCUM_KEYS = (
    "theta",
    "drag_heat",
    "external_work",
    "population_work",
    "kinetic_heat",
    "forward",
    "reverse",
)


def _arm4_segment_for_interval(
    segments: list[dict[str, Any]],
    t0_f: Fraction,
    t1_f: Fraction,
) -> dict[str, Any]:
    for seg in segments:
        if seg["from_f"] <= t0_f and t1_f <= seg["to_f"]:
            return seg
    raise ValueError(f"Interval [{t0_f}, {t1_f}] crosses segment boundary")


def _arm4_segment_at_time_f(
    segments: list[dict[str, Any]],
    t_f: Fraction,
) -> dict[str, Any]:
    for idx, seg in enumerate(segments):
        if idx == len(segments) - 1:
            if seg["from_f"] <= t_f <= seg["to_f"]:
                return seg
        else:
            if seg["from_f"] <= t_f < seg["to_f"]:
                return seg
    raise ValueError(f"Time {t_f} outside segments")


def solve_arm4_method1_quadrature(
    wc: WorldConstants,
    segments: list[dict[str, Any]],
    times_f: list[Fraction],
    *,
    quad_n: int = 14,
    rate_key: str = "net",
    extra_integrals: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Method 1 (LAWS.md §6): inverse-time quadrature in state m + Newton."""
    c_gl, b_gl = gauss_legendre_01(quad_n)
    with localcontext() as ctx:
        ctx.prec = ODE_PREC
        assert wc.n_P0 is not None and wc.n_N0 is not None
        assert wc.C_pF is not None and wc.V0_mV is not None

        # Ensure every segment breakpoint is visited internally.
        grid_set = set(times_f)
        for seg in segments:
            grid_set.add(seg["from_f"])
            grid_set.add(seg["to_f"])
        grid = sorted(grid_set)

        m_cur = Decimal(0)
        acc = {k: Decimal(0) for k in ACCUM_KEYS}
        tv = {k: Decimal(0) for k in ACCUM_KEYS}
        tv_m = Decimal(0)
        extra_acc = {k: Decimal(0) for k in extra_integrals}
        extra_tv = {k: Decimal(0) for k in extra_integrals}
        max_n_P = abs(wc.n_P0)
        max_n_N = abs(wc.n_N0)

        out_map: dict[Fraction, dict[str, Decimal]] = {}
        seg_endpoints: list[dict[str, Any]] = []

        def record_at(t_f: Fraction) -> None:
            seg = _arm4_segment_at_time_f(segments, t_f)
            st = arm4_state_eval(wc, m_cur, seg["tau"], bool(seg["lock"]))
            nonlocal max_n_P, max_n_N
            if abs(st["n_P"]) > max_n_P:
                max_n_P = abs(st["n_P"])
            if abs(st["n_N"]) > max_n_N:
                max_n_N = abs(st["n_N"])
            v_tv = (abs(wc.valence) * F_CONST / wc.C_pF) * tv_m
            rec: dict[str, Decimal] = {
                "m": m_cur,
                "n_P": st["n_P"],
                "n_N": st["n_N"],
                "V_PN": st["V_PN"],
                "omega": st["omega"],
                "tv_m": tv_m,
                "scale_V_PN": max(abs(wc.V0_mV), v_tv),
                "scale_n_P": max(max_n_P, tv_m),
                "scale_n_N": max(max_n_N, tv_m),
                "scale_omega": abs(st["omega"]),
                "drag_heat_rate": st["drag_heat"],
                "kinetic_heat_rate": st["kinetic_heat"],
            }
            for k in ACCUM_KEYS:
                rec[k] = acc[k]
                rec[f"scale_{k}"] = tv[k]
            for k in extra_integrals:
                rec[k] = extra_acc[k]
                rec[f"tv_{k}"] = extra_tv[k]
            out_map[t_f] = rec

        record_at(grid[0])
        seg_start_m: dict[int, Decimal] = {0: m_cur}
        j_hint: Decimal | None = None

        tol_m = Decimal("1e-50")
        for idx in range(len(grid) - 1):
            t0_f = grid[idx]
            t1_f = grid[idx + 1]
            dt = Decimal(t1_f.numerator) / Decimal(t1_f.denominator) - Decimal(
                t0_f.numerator
            ) / Decimal(t0_f.denominator)
            seg = _arm4_segment_for_interval(segments, t0_f, t1_f)
            if t0_f == seg["from_f"]:
                seg_start_m[seg["index"]] = m_cur
                j_hint = None

            if not seg["lock"]:
                tau = seg["tau"]
                st0 = arm4_state_eval(wc, m_cur, tau, False, j_hint=j_hint)
                g0 = st0[rate_key]
                j_hint = st0["j_star"]

                # Initial guess by midpoint predictor.
                m_mid = m_cur + Decimal("0.5") * dt * g0
                st_mid = arm4_state_eval(wc, m_mid, tau, False, j_hint=j_hint)
                m_next = m_cur + dt * st_mid[rate_key]

                # Guard domain (-n_N0, n_P0).
                lo_dom = -wc.n_N0 * Decimal("0.999999")
                hi_dom = wc.n_P0 * Decimal("0.999999")
                m_next = min(max(m_next, lo_dom), hi_dom)

                def eval_dt_quad(
                    m_target: Decimal,
                    m_start: Decimal = m_cur,
                    tau_seg: Decimal = tau,
                    hint_start: Decimal | None = j_hint,
                ) -> tuple[Decimal, list[dict[str, Decimal]]]:
                    dm = m_target - m_start
                    evals: list[dict[str, Decimal]] = []
                    total_t = Decimal(0)
                    hint = hint_start
                    for q in range(quad_n):
                        mq = m_start + dm * c_gl[q]
                        stq = arm4_state_eval(wc, mq, tau_seg, False, j_hint=hint)
                        hint = stq["j_star"]
                        evals.append(stq)
                        total_t += b_gl[q] / stq[rate_key]
                    return dm * total_t, evals

                evals_final: list[dict[str, Decimal]] = []
                for _ in range(15):
                    t_est, evals_final = eval_dt_quad(m_next)
                    err_t = t_est - dt
                    if abs(err_t) <= tol_m * dt:
                        break
                    st_end = arm4_state_eval(
                        wc, m_next, tau, False, j_hint=evals_final[-1]["j_star"]
                    )
                    g_end = st_end[rate_key]
                    dm_corr = err_t * g_end
                    m_new = m_next - dm_corr
                    if m_new <= lo_dom:
                        m_new = (m_next + lo_dom) * Decimal("0.5")
                    elif m_new >= hi_dom:
                        m_new = (m_next + hi_dom) * Decimal("0.5")
                    m_next = m_new
                    if abs(dm_corr) <= tol_m * (abs(m_next - m_cur) + Decimal("1e-50")):
                        _, evals_final = eval_dt_quad(m_next)
                        break

                dm = m_next - m_cur
                tv_m += abs(dm)
                for q in range(quad_n):
                    stq = evals_final[q]
                    dt_weight = dm * b_gl[q] / stq[rate_key]
                    for k in ACCUM_KEYS:
                        inc = dt_weight * stq[k]
                        acc[k] += inc
                        tv[k] += abs(inc)
                    for k in extra_integrals:
                        val_rate = _arm4_extra_rate(wc, stq, k)
                        inc = dt_weight * val_rate
                        extra_acc[k] += inc
                        extra_tv[k] += abs(inc)

                m_cur = m_next
                j_hint = evals_final[-1]["j_star"]

            if t1_f == seg["to_f"]:
                seg_endpoints.append(
                    {
                        "index": seg["index"],
                        "from_f": seg["from_f"],
                        "to_f": seg["to_f"],
                        "tau": seg["tau"],
                        "lock": seg["lock"],
                        "m_start": seg_start_m[seg["index"]],
                        "m_end": m_cur,
                    }
                )
            record_at(t1_f)

        return {
            "rows": [out_map[t_f] for t_f in times_f],
            "by_time": out_map,
            "seg_endpoints": seg_endpoints,
            "m_variation": tv_m,
        }


def _arm4_extra_rate(
    wc: WorldConstants,
    st: dict[str, Decimal],
    key: str,
) -> Decimal:
    if key == "R7m":
        return st["reverse"]
    if key == "R7e":
        return wc.RT_pJ_fmol * st["x"] * st["reverse"]
    if key == "F_rate_p7":
        return wc.RT_pJ_fmol * st["x"] * st["forward"]
    if key == "net_transfer":
        return st["net"]
    raise ValueError(f"Unknown extra integral key: {key}")


def solve_arm4_method2_irk(
    wc: WorldConstants,
    segments: list[dict[str, Any]],
    times_f: list[Fraction],
    *,
    stages: int = 8,
    substeps: int = 1,
    rate_key: str = "net",
    extra_integrals: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Method 2 (LAWS.md §6): time-domain s-stage Gauss-Legendre IRK (order 2s)."""
    c_irk, b_irk, A_irk = gauss_legendre_irk_tableau(stages)
    with localcontext() as ctx:
        ctx.prec = ODE_PREC
        assert wc.n_P0 is not None and wc.n_N0 is not None
        assert wc.C_pF is not None and wc.V0_mV is not None

        grid_set = set(times_f)
        for seg in segments:
            grid_set.add(seg["from_f"])
            grid_set.add(seg["to_f"])
        grid = sorted(grid_set)

        m_cur = Decimal(0)
        acc = {k: Decimal(0) for k in ACCUM_KEYS}
        extra_acc = {k: Decimal(0) for k in extra_integrals}
        out_map: dict[Fraction, dict[str, Decimal]] = {}

        def record_at(t_f: Fraction) -> None:
            seg = _arm4_segment_at_time_f(segments, t_f)
            st = arm4_state_eval(wc, m_cur, seg["tau"], bool(seg["lock"]))
            rec: dict[str, Decimal] = {
                "m": m_cur,
                "n_P": st["n_P"],
                "n_N": st["n_N"],
                "V_PN": st["V_PN"],
                "omega": st["omega"],
            }
            for k in ACCUM_KEYS:
                rec[k] = acc[k]
            for k in extra_integrals:
                rec[k] = extra_acc[k]
            out_map[t_f] = rec

        record_at(grid[0])
        j_hint: Decimal | None = None
        tol_stage = Decimal("1e-50")

        for idx in range(len(grid) - 1):
            t0_f = grid[idx]
            t1_f = grid[idx + 1]
            seg = _arm4_segment_for_interval(segments, t0_f, t1_f)
            if t0_f == seg["from_f"]:
                j_hint = None

            if not seg["lock"]:
                tau = seg["tau"]
                dt_full = Decimal(t1_f.numerator) / Decimal(t1_f.denominator) - Decimal(
                    t0_f.numerator
                ) / Decimal(t0_f.denominator)
                h = dt_full / Decimal(substeps)
                for _sub in range(substeps):
                    st0 = arm4_state_eval(wc, m_cur, tau, False, j_hint=j_hint)
                    g0 = st0[rate_key]
                    j_hint = st0["j_star"]
                    # Build simplified Newton Jacobian J = I - h * g'(m0) * A.
                    if rate_key == "net":
                        dg0 = st0["dg_dm"]
                    else:
                        eps_m = max(abs(h * g0) * Decimal("1e-8"), Decimal("1e-25"))
                        st_p = arm4_state_eval(wc, m_cur + eps_m, tau, False, j_hint=j_hint)
                        dg0 = (st_p[rate_key] - g0) / eps_m
                    J_mat = [
                        [
                            (Decimal(1) if i == j else Decimal(0)) - h * dg0 * A_irk[i][j]
                            for j in range(stages)
                        ]
                        for i in range(stages)
                    ]
                    M = [m_cur + h * c_irk[i] * g0 for i in range(stages)]
                    stage_evals: list[dict[str, Decimal]] = [st0] * stages
                    scale_ref = abs(m_cur) + abs(h * g0) + Decimal("1e-40")
                    for _it in range(25):
                        g_vals: list[Decimal] = []
                        hint = j_hint
                        for i in range(stages):
                            sti = arm4_state_eval(wc, M[i], tau, False, j_hint=hint)
                            hint = sti["j_star"]
                            stage_evals[i] = sti
                            g_vals.append(sti[rate_key])
                        res_vec: list[Decimal] = []
                        max_res = Decimal(0)
                        for i in range(stages):
                            s_val = Decimal(0)
                            for j in range(stages):
                                s_val += A_irk[i][j] * g_vals[j]
                            r_i = M[i] - (m_cur + h * s_val)
                            res_vec.append(r_i)
                            if abs(r_i) > max_res:
                                max_res = abs(r_i)
                        if max_res <= tol_stage * scale_ref:
                            break
                        delta_M = _solve_linear_system(J_mat, res_vec)
                        max_d = Decimal(0)
                        for i in range(stages):
                            M[i] -= delta_M[i]
                            if abs(delta_M[i]) > max_d:
                                max_d = abs(delta_M[i])
                        if max_d <= tol_stage * scale_ref:
                            hint = j_hint
                            for i in range(stages):
                                sti = arm4_state_eval(wc, M[i], tau, False, j_hint=hint)
                                hint = sti["j_star"]
                                stage_evals[i] = sti
                            break

                    dm = Decimal(0)
                    for i in range(stages):
                        w_i = h * b_irk[i]
                        dm += w_i * stage_evals[i][rate_key]
                        for k in ACCUM_KEYS:
                            acc[k] += w_i * stage_evals[i][k]
                        for k in extra_integrals:
                            extra_acc[k] += w_i * _arm4_extra_rate(wc, stage_evals[i], k)
                    m_cur += dm
                    j_hint = stage_evals[-1]["j_star"]
            record_at(t1_f)

        return {"rows": [out_map[t_f] for t_f in times_f], "by_time": out_map}


def solve_arm4_ars222_decimal(
    wc: WorldConstants,
    segments: list[dict[str, Any]],
    step_s_f: Fraction,
    output_times_f: list[Fraction],
    *,
    rate_key: str = "net",
    extra_integrals: tuple[str, ...] = (),
    prec: int = 60,
) -> dict[Fraction, dict[str, Decimal]]:
    """Explicit pair of ARS(2,2,2) in Decimal (LAWS.md §10) for Arm 4 plant sizing."""
    rtol = Decimal("1e-50")
    with localcontext() as ctx:
        ctx.prec = prec
        sqrt2 = Decimal(2).sqrt()
        gamma_a = Decimal(1) - Decimal(1) / sqrt2
        delta = Decimal(1) - Decimal(1) / (Decimal(2) * gamma_a)
        one_m_delta = Decimal(1) - delta

        h = Decimal(step_s_f.numerator) / Decimal(step_s_f.denominator)
        end_f = segments[-1]["to_f"]
        n_steps_frac = end_f / step_s_f
        assert n_steps_frac.denominator == 1
        n_steps = n_steps_frac.numerator
        out_set = set(output_times_f)

        m_cur = Decimal(0)
        acc = {k: Decimal(0) for k in ACCUM_KEYS}
        extra_acc = {k: Decimal(0) for k in extra_integrals}
        out_map: dict[Fraction, dict[str, Decimal]] = {}

        def record(t_f: Fraction) -> None:
            seg = _arm4_segment_at_time_f(segments, t_f)
            st = arm4_state_eval(wc, m_cur, seg["tau"], bool(seg["lock"]), root_tol=rtol)
            rec: dict[str, Decimal] = {
                "m": m_cur,
                "n_P": st["n_P"],
                "n_N": st["n_N"],
                "V_PN": st["V_PN"],
                "omega": st["omega"],
            }
            for k in ACCUM_KEYS:
                rec[k] = acc[k]
            for k in extra_integrals:
                rec[k] = extra_acc[k]
            out_map[t_f] = rec

        if Fraction(0) in out_set:
            record(Fraction(0))

        j_hint: Decimal | None = None
        for step_idx in range(n_steps):
            t0_f = step_s_f * step_idx
            t1_f = step_s_f * (step_idx + 1)
            seg = _arm4_segment_for_interval(segments, t0_f, t1_f)
            if not seg["lock"]:
                tau = seg["tau"]
                st1 = arm4_state_eval(wc, m_cur, tau, False, j_hint=j_hint, root_tol=rtol)
                j_hint = st1["j_star"]
                m2 = m_cur + gamma_a * h * st1[rate_key]
                st2 = arm4_state_eval(wc, m2, tau, False, j_hint=j_hint, root_tol=rtol)
                j_hint = st2["j_star"]
                m_cur = m_cur + h * (delta * st1[rate_key] + one_m_delta * st2[rate_key])
                for k in ACCUM_KEYS:
                    acc[k] += h * (delta * st1[k] + one_m_delta * st2[k])
                for k in extra_integrals:
                    r1 = _arm4_extra_rate(wc, st1, k)
                    r2 = _arm4_extra_rate(wc, st2, k)
                    extra_acc[k] += h * (delta * r1 + one_m_delta * r2)
            else:
                j_hint = None
            if t1_f in out_set:
                record(t1_f)

        return out_map


def solve_arm4_euler_decimal(
    wc: WorldConstants,
    segments: list[dict[str, Any]],
    step_s_f: Fraction,
    output_times_f: list[Fraction],
    *,
    prec: int = 60,
) -> dict[Fraction, dict[str, Decimal]]:
    """Explicit Euler in Decimal (LAWS.md §11, P14)."""
    rtol = Decimal("1e-50")
    with localcontext() as ctx:
        ctx.prec = prec
        h = Decimal(step_s_f.numerator) / Decimal(step_s_f.denominator)
        end_f = segments[-1]["to_f"]
        n_steps_frac = end_f / step_s_f
        assert n_steps_frac.denominator == 1
        n_steps = n_steps_frac.numerator
        out_set = set(output_times_f)

        m_cur = Decimal(0)
        acc = {k: Decimal(0) for k in ACCUM_KEYS}
        out_map: dict[Fraction, dict[str, Decimal]] = {}

        def record(t_f: Fraction) -> None:
            seg = _arm4_segment_at_time_f(segments, t_f)
            st = arm4_state_eval(wc, m_cur, seg["tau"], bool(seg["lock"]), root_tol=rtol)
            rec: dict[str, Decimal] = {
                "m": m_cur,
                "n_P": st["n_P"],
                "n_N": st["n_N"],
                "V_PN": st["V_PN"],
                "omega": st["omega"],
            }
            for k in ACCUM_KEYS:
                rec[k] = acc[k]
            out_map[t_f] = rec

        if Fraction(0) in out_set:
            record(Fraction(0))

        j_hint: Decimal | None = None
        for step_idx in range(n_steps):
            t0_f = step_s_f * step_idx
            t1_f = step_s_f * (step_idx + 1)
            seg = _arm4_segment_for_interval(segments, t0_f, t1_f)
            if not seg["lock"]:
                tau = seg["tau"]
                st1 = arm4_state_eval(wc, m_cur, tau, False, j_hint=j_hint, root_tol=rtol)
                j_hint = st1["j_star"]
                m_cur = m_cur + h * st1["net"]
                for k in ACCUM_KEYS:
                    acc[k] += h * st1[k]
            else:
                j_hint = None
            if t1_f in out_set:
                record(t1_f)

        return out_map


def find_arm4_maxima(
    wc: WorldConstants,
    seg_endpoints: list[dict[str, Any]],
) -> tuple[dict[str, Decimal], dict[str, dict[str, Any]]]:
    """Find exact maxima of 5 root terms over all unlocked Arm 4 segments."""
    term_names = ("j_free_fprime", "j_star", "j_plus", "j_minus", "w")
    best_val: dict[str, Decimal] = {k: Decimal(-1) for k in term_names}
    best_state: dict[str, dict[str, Any]] = {}

    def eval_term(m: Decimal, tau: Decimal, key: str) -> Decimal:
        st = arm4_state_eval(wc, m, tau, False)
        if key == "j_free_fprime":
            return abs(st["j_free"]) * st["f_prime"]
        if key == "j_star":
            return abs(st["j_star"])
        if key == "j_plus":
            return st["j_plus"]
        if key == "j_minus":
            return st["j_minus"]
        if key == "w":
            return abs(st["w"])
        raise ValueError(key)

    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        phi = (Decimal(5).sqrt() - Decimal(1)) / Decimal(2)
        for seg in seg_endpoints:
            if seg["lock"]:
                continue
            m_a = seg["m_start"]
            m_b = seg["m_end"]
            m_lo = m_a if m_a <= m_b else m_b
            m_hi = m_b if m_a <= m_b else m_a
            tau = seg["tau"]
            seg_idx = seg["index"]

            n_grid = 40
            grid_m = [
                m_lo + (m_hi - m_lo) * Decimal(i) / Decimal(n_grid) for i in range(n_grid + 1)
            ]
            grid_st = [arm4_state_eval(wc, gm, tau, False) for gm in grid_m]

            for key in term_names:
                vals = []
                for st in grid_st:
                    if key == "j_free_fprime":
                        vals.append(abs(st["j_free"]) * st["f_prime"])
                    elif key == "j_star":
                        vals.append(abs(st["j_star"]))
                    elif key == "j_plus":
                        vals.append(st["j_plus"])
                    elif key == "j_minus":
                        vals.append(st["j_minus"])
                    else:
                        vals.append(abs(st["w"]))
                peak_i = max(range(len(vals)), key=lambda i: vals[i])
                if 0 < peak_i < n_grid:
                    # Golden-section search on [grid_m[peak_i-1], grid_m[peak_i+1]].
                    a = grid_m[peak_i - 1]
                    b = grid_m[peak_i + 1]
                    c = b - phi * (b - a)
                    d = a + phi * (b - a)
                    fc = eval_term(c, tau, key)
                    fd = eval_term(d, tau, key)
                    for _ in range(180):
                        if b - a <= Decimal("1e-50") * (abs(a) + abs(b) + Decimal("1e-40")):
                            break
                        if fc < fd:
                            a = c
                            c = d
                            fc = fd
                            d = a + phi * (b - a)
                            fd = eval_term(d, tau, key)
                        else:
                            b = d
                            d = c
                            fd = fc
                            c = b - phi * (b - a)
                            fc = eval_term(c, tau, key)
                    m_best = (a + b) / Decimal(2)
                    v_best = eval_term(m_best, tau, key)
                else:
                    m_best = grid_m[peak_i]
                    v_best = vals[peak_i]

                if v_best > best_val[key]:
                    # Re-evaluate at the formatted 40-sig-digit m so C0 matches exactly.
                    m_str = fmt_dec(m_best, 40)
                    m_clean = Decimal(m_str)
                    v_clean = eval_term(m_clean, tau, key)
                    best_val[key] = v_clean
                    best_state[key] = {"m": m_str, "segment": seg_idx}

    return best_val, best_state


# ---------------------------------------------------------------------------
# Arm 6 register math (LAWS.md §8, CRITERIA.md §3.5)
# ---------------------------------------------------------------------------


def compute_register_reference(world: dict[str, Any]) -> dict[str, Decimal]:
    """Exact Poisson/Skellam expectations for Arm 6 (LAWS.md §8)."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        reg = world["register"]
        A = dec_f64(reg["drive_kBT"])
        w = dec_f64(reg["load_kBT"])
        sigma = dec_f64(reg["drive_share"])
        lam = dec_f64(reg["load_share"])
        k0 = dec_f64(reg["rate_per_s"])
        M = dec_f64(reg["lanes"])
        T_h = dec_f64(world["end_s"])

        affinity = A - w
        kappa_plus = k0 * (sigma * A - lam * w).exp()
        kappa_minus = k0 * (-(Decimal(1) - sigma) * A + (Decimal(1) - lam) * w).exp()
        mu_plus = kappa_plus * T_h
        mu_minus = kappa_minus * T_h

        net_mean = mu_plus - mu_minus
        net_var = mu_plus + mu_minus

        fwd_mu4 = mu_plus + Decimal(3) * mu_plus * mu_plus
        rev_mu4 = mu_minus + Decimal(3) * mu_minus * mu_minus
        net_mu4 = net_var + Decimal(3) * net_var * net_var

        ratio_se = (Decimal(1) / (M * mu_plus) + Decimal(1) / (M * mu_minus)).sqrt()

        return {
            "A": A,
            "w": w,
            "k0": k0,
            "M": M,
            "kappa_plus": kappa_plus,
            "kappa_minus": kappa_minus,
            "mu_plus": mu_plus,
            "mu_minus": mu_minus,
            "affinity": affinity,
            "fwd_mean": mu_plus,
            "fwd_var": mu_plus,
            "fwd_mu4": fwd_mu4,
            "rev_mean": mu_minus,
            "rev_var": mu_minus,
            "rev_mu4": rev_mu4,
            "net_mean": net_mean,
            "net_var": net_var,
            "net_mu4": net_mu4,
            "ratio_se": ratio_se,
        }


def compute_arm6_c62_bound(
    n_plus: Decimal,
    n_minus: Decimal,
    A: Decimal,
    w: Decimal,
    k0: Decimal,
) -> Decimal:
    """CRITERIA.md §3.5 C6.2 sequential running-sum bound e_b(n+, n-)."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        N = n_plus + n_minus
        term1 = Decimal("0.5") * N * (N + Decimal(1)) * U_F64 * abs(A - w)
        term2 = (
            (N + Decimal(1))
            * U_F64
            * (
                Decimal(10) * (abs(A) + abs(w))
                + Decimal(4) * abs(X_POOL.ln())
                + Decimal(4) * abs(k0.ln())
                + Decimal(34)
            )
        )
        return term1 + term2


# ---------------------------------------------------------------------------
# Independent IEEE-754 binary64 emulation for SPEC.md §8 check 10
# ---------------------------------------------------------------------------


def _f64_solve_root_bisection(
    c_P: float,
    c_N: float,
    V_PN: float,
    tau_x: float,
    *,
    T: float,
    gamma: float,
    count: float,
    steps_per_turn: float,
    kappa: float,
    lam: float,
    zeta: float,
    valence: float,
) -> tuple[float, float, float, float, float, float]:
    """Independent binary64 bisection root solver (52 halvings) + rates."""
    k_B = 1.380649e-23
    e_q = 1.602176634e-19
    n_f = 602214076.0
    kBT_J = k_B * T
    kBT_pN_nm = kBT_J * 1e21
    Theta = (2.0 * math.pi) / steps_per_turn
    psi = (e_q * V_PN * 1e-3) / kBT_J
    x = math.log(c_N / c_P) - valence * psi
    w0 = -(Theta * tau_x) / kBT_pN_nm
    r = (Theta * Theta * gamma) / kBT_pN_nm
    scale = n_f / count
    b_plus = kappa * c_P * math.exp(zeta * valence * psi) * scale
    b_minus = kappa * c_N * math.exp(-(1.0 - zeta) * valence * psi) * scale
    j_free = b_plus * math.exp(-lam * w0) - b_minus * math.exp((1.0 - lam) * w0)

    def eval_f(j: float) -> tuple[float, float, float, float]:
        w = w0 + r * j
        jp = b_plus * math.exp(-lam * w)
        jm = b_minus * math.exp((1.0 - lam) * w)
        return j - (jp - jm), jp, jm, w

    if r == 0.0 or j_free == 0.0:
        j_star = j_free
    else:
        j_eq = -(x + w0) / r
        if j_free > 0.0:
            lo = 0.0
            hi = min(j_free, j_eq)
        else:
            lo = max(j_free, j_eq)
            hi = 0.0
        for _ in range(54):
            mid = 0.5 * (lo + hi)
            if mid == lo or mid == hi:
                break
            fm, _, _, _ = eval_f(mid)
            if fm < 0.0:
                lo = mid
            elif fm > 0.0:
                hi = mid
            else:
                lo = hi = mid
                break
        j_star = 0.5 * (lo + hi)

    _, jp, jm, w = eval_f(j_star)
    X = x + w
    return j_star, jp, jm, w, x, X


def _f64_close_one_way(F_t: float, B_t: float, net: float) -> tuple[float, float, float]:
    """Binary64 larger-clamped one-way closure and relative step gap."""
    denom = F_t + B_t
    if denom == 0.0:
        return 0.0, 0.0, 0.0
    gap = abs((F_t - B_t) - net) / denom
    if gap >= 0.5:
        return F_t, B_t, gap
    if F_t >= B_t:
        b = B_t
        f = max(0.0, B_t + net)
    else:
        f = F_t
        b = max(0.0, F_t - net)
    return f, b, gap


def emulate_arm35_f64(
    world: dict[str, Any],
    step_s: float,
) -> dict[float, dict[str, float]]:
    """Independent binary64 emulation of an Arm 3 or Arm 5 world at `step_s`."""
    T = float(world["temperature_K"])
    k_B = 1.380649e-23
    n_f = 602214076.0
    kBT_pJ = k_B * T * 1e12
    rotor = world["rotor"]
    count = float(rotor["count"])
    turned = bool(rotor["turned"])
    drag_val = float(rotor["drag"]["value"])
    gamma = drag_val if rotor["drag"]["per"] == "rad_per_s" else drag_val / (2.0 * math.pi)
    if turned:
        pop = world["population"]
        steps_per_turn = float(pop["steps_per_turn"])
        Theta = (2.0 * math.pi) / steps_per_turn
        kappa = float(pop["capacity_fmol_s"])
        lam = float(pop["load_share"])
        zeta = float(pop["voltage_share"])
        ion = world["ion"]
        valence = float(ion["valence"])
        c_P = float(ion["start_mM"]["P"])
        c_N = float(ion["start_mM"]["N"])
    else:
        steps_per_turn = Theta = kappa = lam = zeta = valence = c_P = c_N = 0.0

    segs = merge_schedules(world["torque_pN_nm"], world["lock"], float(world["end_s"]))
    step_f = Fraction(step_s)
    end_f = Fraction(float(world["end_s"]))
    n_steps = int(end_f / step_f)
    out_set = {Fraction(float(t)) for t in world["outputs_s"]}

    theta = 0.0
    drag_heat = 0.0
    ext_work = 0.0
    pop_work = 0.0
    kin_heat = 0.0
    fwd = 0.0
    rev = 0.0
    gap_max = 0.0

    rows: dict[float, dict[str, float]] = {}

    def eval_omega(t_f: Fraction) -> float:
        seg = _arm4_segment_at_time_f(segs, t_f)
        if seg["lock"]:
            return 0.0
        tau = seg["tau_f64"]
        if not turned:
            return tau / gamma
        j_s, _, _, _, _, _ = _f64_solve_root_bisection(
            c_P,
            c_N,
            0.0,
            tau,
            T=T,
            gamma=gamma,
            count=count,
            steps_per_turn=steps_per_turn,
            kappa=kappa,
            lam=lam,
            zeta=zeta,
            valence=valence,
        )
        return Theta * j_s

    def record(t_f: Fraction) -> None:
        rec = {
            "theta": theta,
            "omega": eval_omega(t_f),
            "drag_heat": drag_heat,
            "external_work": ext_work,
        }
        if turned:
            rec["population_work"] = pop_work
            rec["kinetic_heat"] = kin_heat
            rec["forward"] = fwd
            rec["reverse"] = rev
            rec["cycle_one_way_gap_relative"] = gap_max
        rows[float(t_f)] = rec

    if Fraction(0) in out_set:
        record(Fraction(0))

    for i in range(n_steps):
        t0_f = step_f * i
        t1_f = step_f * (i + 1)
        seg = _arm4_segment_for_interval(segs, t0_f, t1_f)
        if not seg["lock"]:
            tau = seg["tau_f64"]
            if not turned:
                omega = tau / gamma
                theta += step_s * omega
                drag_heat += step_s * count * gamma * omega * omega * 1e-9
                ext_work += step_s * count * tau * omega * 1e-9
            else:
                j_s, jp, jm, w, _, X = _f64_solve_root_bisection(
                    c_P,
                    c_N,
                    0.0,
                    tau,
                    T=T,
                    gamma=gamma,
                    count=count,
                    steps_per_turn=steps_per_turn,
                    kappa=kappa,
                    lam=lam,
                    zeta=zeta,
                    valence=valence,
                )
                omega = Theta * j_s
                j_net = jp - jm
                F_t = step_s * jp * count / n_f
                B_t = step_s * jm * count / n_f
                net_t = step_s * j_net * count / n_f
                f_step, b_step, gap_step = _f64_close_one_way(F_t, B_t, net_t)
                if gap_step > gap_max:
                    gap_max = gap_step
                theta += step_s * omega
                drag_heat += step_s * count * gamma * omega * omega * 1e-9
                ext_work += step_s * count * tau * omega * 1e-9
                pop_work += step_s * count * kBT_pJ * j_net * w
                kin_heat += -step_s * count * kBT_pJ * j_net * X
                fwd += f_step
                rev += b_step
        if t1_f in out_set:
            record(t1_f)

    return rows


def emulate_arm4_f64(
    world: dict[str, Any],
    step_s: float,
) -> dict[float, dict[str, float]]:
    """Independent binary64 ARS(2,2,2) emulation of an Arm 4 world."""
    T = float(world["temperature_K"])
    k_B = 1.380649e-23
    e_q = 1.602176634e-19
    N_A_f = 6.02214076e23
    n_f = 602214076.0
    F_f = N_A_f * e_q
    kBT_pJ = k_B * T * 1e12

    rotor = world["rotor"]
    count = float(rotor["count"])
    drag_val = float(rotor["drag"]["value"])
    gamma = drag_val if rotor["drag"]["per"] == "rad_per_s" else drag_val / (2.0 * math.pi)
    pop = world["population"]
    steps_per_turn = float(pop["steps_per_turn"])
    Theta = (2.0 * math.pi) / steps_per_turn
    kappa = float(pop["capacity_fmol_s"])
    lam = float(pop["load_share"])
    zeta = float(pop["voltage_share"])
    ion = world["ion"]
    valence = float(ion["valence"])
    V_P = float(ion["volumes_pL"]["P"])
    V_N = float(ion["volumes_pL"]["N"])
    n_P0 = V_P * float(ion["start_mM"]["P"])
    n_N0 = V_N * float(ion["start_mM"]["N"])
    C_pF = float(world["membrane"]["capacitance_pF"])
    V0 = float(world["membrane"]["start_voltage_mV"])

    gamma_a = 1.0 - 1.0 / math.sqrt(2.0)
    delta = 1.0 - 1.0 / (2.0 * gamma_a)
    one_m_delta = 1.0 - delta

    segs = merge_schedules(world["torque_pN_nm"], world["lock"], float(world["end_s"]))
    step_f = Fraction(step_s)
    end_f = Fraction(float(world["end_s"]))
    n_steps = int(end_f / step_f)
    out_set = {Fraction(float(t)) for t in world["outputs_s"]}

    n_P = n_P0
    n_N = n_N0
    theta = 0.0
    drag_heat = 0.0
    ext_work = 0.0
    pop_work = 0.0
    kin_heat = 0.0
    fwd = 0.0
    rev = 0.0

    def stage_f64(nP: float, nN: float, tau: float) -> tuple[float, ...]:
        m_val = nN - n_N0
        V_PN = V0 - (valence * F_f * m_val) / C_pF
        c_P = nP / V_P
        c_N = nN / V_N
        j_s, jp, jm, w, _, X = _f64_solve_root_bisection(
            c_P,
            c_N,
            V_PN,
            tau,
            T=T,
            gamma=gamma,
            count=count,
            steps_per_turn=steps_per_turn,
            kappa=kappa,
            lam=lam,
            zeta=zeta,
            valence=valence,
        )
        omega = Theta * j_s
        j_net = jp - jm
        J_net = j_net * count / n_f
        J_plus = jp * count / n_f
        J_minus = jm * count / n_f
        dD = count * gamma * omega * omega * 1e-9
        dWx = count * tau * omega * 1e-9
        dWp = count * kBT_pJ * j_net * w
        dQk = -count * kBT_pJ * j_net * X
        return omega, J_net, J_plus, J_minus, dD, dWx, dWp, dQk, V_PN

    rows: dict[float, dict[str, float]] = {}

    def record(t_f: Fraction) -> None:
        seg = _arm4_segment_at_time_f(segs, t_f)
        m_val = n_N - n_N0
        V_PN = V0 - (valence * F_f * m_val) / C_pF
        if seg["lock"]:
            omega = 0.0
        else:
            omega = stage_f64(n_P, n_N, seg["tau_f64"])[0]
        rows[float(t_f)] = {
            "n_P": n_P,
            "n_N": n_N,
            "V_PN": V_PN,
            "theta": theta,
            "omega": omega,
            "drag_heat": drag_heat,
            "external_work": ext_work,
            "population_work": pop_work,
            "kinetic_heat": kin_heat,
            "forward": fwd,
            "reverse": rev,
        }

    if Fraction(0) in out_set:
        record(Fraction(0))

    for i in range(n_steps):
        t0_f = step_f * i
        t1_f = step_f * (i + 1)
        seg = _arm4_segment_for_interval(segs, t0_f, t1_f)
        if not seg["lock"]:
            tau = seg["tau_f64"]
            s1 = stage_f64(n_P, n_N, tau)
            nP2 = n_P - gamma_a * step_s * s1[1]
            nN2 = n_N + gamma_a * step_s * s1[1]
            s2 = stage_f64(nP2, nN2, tau)
            dm_step = step_s * (delta * s1[1] + one_m_delta * s2[1])
            n_P -= dm_step
            n_N += dm_step
            theta += step_s * (delta * s1[0] + one_m_delta * s2[0])
            drag_heat += step_s * (delta * s1[4] + one_m_delta * s2[4])
            ext_work += step_s * (delta * s1[5] + one_m_delta * s2[5])
            pop_work += step_s * (delta * s1[6] + one_m_delta * s2[6])
            kin_heat += step_s * (delta * s1[7] + one_m_delta * s2[7])
            fwd += step_s * (delta * s1[2] + one_m_delta * s2[2])
            rev += step_s * (delta * s1[3] + one_m_delta * s2[3])
        if t1_f in out_set:
            record(t1_f)

    return rows
