"""High-precision Decimal physics and post-D460 arithmetic bounds for ``rotary-load-v3``.

All formulas are implemented strictly from ``validation/rotary_load_v3/spec/LAWS.md``
(sections 0-8, 10-11) and ``validation/rotary_load_v3/spec/CRITERIA.md`` using only the
Python standard library (zero imports from ``cells``).

All derived ``Decimal`` constants (``TWO_PI_DEC``, ``U_DEC``, ``TWO_POW_NEG_52_DEC``,
``R_GAS``, ``F_CONST``, ``FARADAY``, ``LN_X_POOL_ABS``, ``LN2_DEC``) are computed
strictly inside ``localcontext(prec=CONST_PREC)`` (``CONST_PREC = 90 >= 80 >= 70``),
never at module import time under Python's 28-digit default context (D459 finding 2,
``CRITERIA.md §1 & §5.3 T21``).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from typing import Any

# Precision for derived constants and internal Decimal computations
# (spec requires >= 70 digits for derived constants and >= 80 digits for strict C0).
CONST_PREC = 90
CALC_PREC = 80

# Exact SI defining constants (LAWS.md §0).
N_A_STR = "6.02214076e23"
K_B_STR = "1.380649e-23"
E_CHARGE_STR = "1.602176634e-19"
N_F_STR = "602214076"

N_A = Decimal(N_A_STR)
K_B = Decimal(K_B_STR)
E_CHARGE = Decimal(E_CHARGE_STR)
N_F = Decimal(N_F_STR)
X_POOL = Decimal("602.214076")  # N_A * 1e-21 L * 1 M

# 95-digit Machin-verified pi (spec requires >= 80 decimal digits).
PI_STR = (
    "3.14159265358979323846264338327950288419716939937510"
    "58209749445923078164062862089986280348253421"
)
PI = Decimal(PI_STR)
PI_DEC = PI

# IEEE-754 binary64 float unit roundoff.
U_FLOAT = math.ldexp(1.0, -53)

# ALL derived Decimal constants computed strictly inside localcontext(prec=CONST_PREC)!
with localcontext() as _const_ctx:
    _const_ctx.prec = CONST_PREC
    TWO_PI_DEC = Decimal(2) * PI_DEC
    U_DEC = Decimal(1) / (Decimal(2) ** 53)
    TWO_POW_NEG_52_DEC = Decimal(1) / (Decimal(2) ** 52)
    R_GAS = N_A * K_B  # J / (mol * K), exact SI product
    F_CONST = N_A * E_CHARGE  # C / mol, exact SI product
    FARADAY = F_CONST
    LN_X_POOL_ABS = abs(X_POOL.ln())
    LN2_DEC = Decimal(2).ln()

# Accumulation counts (CRITERIA.md §1).
K_ACC = Decimal(32)
K_OMEGA = Decimal(8)
K_SMALL = Decimal(6)
K_LARGE = Decimal(20)

# Ceilings on engine constants (CRITERIA.md §1, §6).
CEILING_L_BR = 52
CEILING_C_PLUS = Decimal(1024)
CEILING_C_MINUS = Decimal(1024)
CEILING_C_NET = Decimal(1024)
CEILING_A_MAX = Decimal("60.0")


@dataclass(frozen=True)
class EngineConstants:
    """Engine arithmetic constants entering v3 bounds (CRITERIA.md §1, §6)."""

    bracket_halvings: int
    c_forward: Decimal
    c_reverse: Decimal
    c_net: Decimal
    argument_bound: Decimal

    @property
    def k4(self) -> Decimal:
        """Arm 4 accumulation count K_4 = 64 + c_+ + c_- + c_net."""
        with localcontext() as ctx:
            ctx.prec = CALC_PREC
            return Decimal(64) + self.c_forward + self.c_reverse + self.c_net


CEILING_CONSTANTS = EngineConstants(
    bracket_halvings=CEILING_L_BR,
    c_forward=CEILING_C_PLUS,
    c_reverse=CEILING_C_MINUS,
    c_net=CEILING_C_NET,
    argument_bound=CEILING_A_MAX,
)


def dec_from_float(x: float | int) -> Decimal:
    """Exact Decimal value of the nearest binary64 double for a declared literal."""
    return Decimal.from_float(float(x))


def dec_from_str(s: str) -> Decimal:
    """Parse a finite decimal string cleanly into Decimal."""
    d = Decimal(s)
    if not d.is_finite():
        raise ValueError(f"Non-finite decimal literal: {s!r}")
    return d


def float_bits(x: float) -> bytes:
    """Exact 8-byte IEEE-754 big-endian bit pattern (distinguishes +0.0 and -0.0)."""
    return struct.pack("!d", float(x))


def float_bits_equal(a: float, b: float) -> bool:
    """Bit-for-bit equality on binary64 doubles, sign of zero included."""
    return float_bits(a) == float_bits(b)


def is_zero_either_sign(x: float) -> bool:
    """Return True iff x is finite binary64 +0.0 or -0.0 (never subnormal)."""
    return math.isfinite(x) and x == 0.0


def exact_step_count(t_val: float | int, h_val: float | int) -> int | None:
    """Return exact integer S = t / h on registered literals, or None if not integer."""
    ft = Fraction(str(t_val))
    fh = Fraction(str(h_val))
    if fh <= 0:
        return None
    q = ft / fh
    if q.denominator != 1 or q.numerator < 0:
        return None
    return q.numerator


def ulp_sig(x: Decimal, digits: int = 40) -> Decimal:
    """One unit in the ``digits``-th significant digit of x (0 if x == 0)."""
    if x == 0:
        return Decimal(0)
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        return Decimal(10) ** (x.adjusted() - (digits - 1))


@lru_cache(maxsize=512)
def ln_dec(x: Decimal) -> Decimal:
    """Natural logarithm at CALC_PREC significant digits."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        return x.ln()


def exp_dec(x: Decimal) -> Decimal:
    """Exponential at CALC_PREC significant digits."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        return x.exp()


def sqrt_dec(x: Decimal) -> Decimal:
    """Square root at CALC_PREC significant digits."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        return x.sqrt()


def world_kbt_pnnm(temperature_k: float | int) -> Decimal:
    """k_B * T in pN*nm (LAWS.md §0)."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        t_dec = dec_from_float(temperature_k)
        return K_B * t_dec * Decimal("1e21")


def world_gamma_rad(drag: dict[str, Any]) -> Decimal:
    """Rotor drag gamma in pN*nm*s/rad (LAWS.md §1)."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        val = dec_from_float(drag["value"])
        per = drag["per"]
        if per == "rad_per_s":
            return val
        if per == "Hz":
            return val / TWO_PI_DEC
        raise ValueError(f"Unsupported drag.per: {per!r}")


def world_theta_step(steps_per_turn: int) -> Decimal:
    """Step angle Theta = 2*pi / c in rad/step (LAWS.md §2)."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        return TWO_PI_DEC / Decimal(steps_per_turn)


def merged_schedule_segments(
    torque_sched: list[list[float | int]],
    lock_sched: list[list[float | int]],
    end_s: float | int,
) -> list[dict[str, Any]]:
    """Build merged (torque, lock) piecewise-constant segments on [0, end_s].

    Per SPEC.md §0 and LAWS.md §0: each segment k runs on [t_k, t_{k+1}),
    and the last segment runs on [t_last, end_s] (horizon included).
    """
    t_times = [(Fraction(str(t)), float(t), float(v)) for t, v in torque_sched]
    l_times = [(Fraction(str(t)), float(t), int(v)) for t, v in lock_sched]
    end_f = Fraction(str(end_s))

    knots_frac = sorted({t for t, _, _ in t_times} | {t for t, _, _ in l_times})
    if not knots_frac or knots_frac[0] != 0:
        raise ValueError("Schedules must start at t = 0")

    def active_torque(tf: Fraction) -> float:
        val = t_times[0][2]
        for tk, _, vk in t_times:
            if tk <= tf:
                val = vk
            else:
                break
        return val

    def active_lock(tf: Fraction) -> int:
        val = l_times[0][2]
        for tk, _, vk in l_times:
            if tk <= tf:
                val = vk
            else:
                break
        return val

    segments: list[dict[str, Any]] = []
    for idx, tf in enumerate(knots_frac):
        to_f = knots_frac[idx + 1] if idx + 1 < len(knots_frac) else end_f
        segments.append(
            {
                "index": idx,
                "from_frac": tf,
                "to_frac": to_f,
                "from_s": float(tf),
                "to_s": float(to_f),
                "torque": active_torque(tf),
                "lock": active_lock(tf),
                "is_last": idx == len(knots_frac) - 1,
            }
        )
    return segments


def segment_for_time(segments: list[dict[str, Any]], t_val: float | int) -> dict[str, Any]:
    """Return the active segment at time t_val (t_k <= t < t_{k+1}, last includes end_s)."""
    tf = Fraction(str(t_val))
    for seg in segments:
        if seg["is_last"]:
            if seg["from_frac"] <= tf <= seg["to_frac"]:
                return seg
        else:
            if seg["from_frac"] <= tf < seg["to_frac"]:
                return seg
    raise ValueError(f"Time {t_val} outside schedule segments")


def segment_overlap(seg: dict[str, Any], t_val: float | int) -> Decimal:
    """Exact Decimal overlap |[from, to) intersect [0, t]|."""
    tf = Fraction(str(t_val))
    lo = seg["from_frac"]
    hi = min(seg["to_frac"], tf)
    if hi <= lo:
        return Decimal(0)
    diff = hi - lo
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        return Decimal(diff.numerator) / Decimal(diff.denominator)


def solve_root_decimal(
    b_plus: Decimal,
    b_minus: Decimal,
    r: Decimal,
    w0: Decimal,
    lam: Decimal,
) -> dict[str, Decimal]:
    """Solve f(j) = j - b^+ exp(-lam*(w0 + r*j)) + b^- exp((1-lam)*(w0 + r*j)) = 0.

    Returns exact high-precision Decimal dict containing:
    ``j_star``, ``j_free``, ``j_plus``, ``j_minus``, ``f_prime``, ``w_star``,
    ``j_plus_0``, ``j_minus_0``.
    """
    with localcontext() as ctx:
        ctx.prec = CALC_PREC + 10
        one_minus_lam = Decimal(1) - lam

        j_plus_0 = b_plus * (-lam * w0).exp()
        j_minus_0 = b_minus * (one_minus_lam * w0).exp()
        j_free = j_plus_0 - j_minus_0

        if r == 0:
            j_star = j_free
        elif j_free == 0:
            j_star = Decimal(0)
        else:
            # f(j) is strictly increasing with f'(j) >= 1, root lies between 0 and j_free.
            lo = Decimal(0) if j_free > 0 else j_free
            hi = j_free if j_free > 0 else Decimal(0)

            def eval_f_df(j: Decimal) -> tuple[Decimal, Decimal]:
                w = w0 + r * j
                jp = b_plus * (-lam * w).exp()
                jm = b_minus * (one_minus_lam * w).exp()
                f_val = j - (jp - jm)
                df_val = Decimal(1) + r * (lam * jp + one_minus_lam * jm)
                return f_val, df_val

            # Bracketed Newton-Raphson with bisection safeguard to 78+ digits.
            j = (lo + hi) / Decimal(2)
            tol_step = Decimal("1e-78") * max(abs(j_free), Decimal(1))
            for _ in range(500):
                f_val, df_val = eval_f_df(j)
                if f_val == 0:
                    break
                if f_val < 0:
                    lo = j
                else:
                    hi = j
                if hi - lo <= tol_step:
                    j = (lo + hi) / Decimal(2)
                    break
                cand = j - f_val / df_val
                if lo < cand < hi:
                    j = cand
                else:
                    j = (lo + hi) / Decimal(2)
            j_star = j

        w_star = w0 + r * j_star
        j_plus = b_plus * (-lam * w_star).exp()
        j_minus = b_minus * (one_minus_lam * w_star).exp()
        f_prime = Decimal(1) + r * (lam * j_plus + one_minus_lam * j_minus)
        return {
            "j_star": j_star,
            "j_free": j_free,
            "j_plus": j_plus,
            "j_minus": j_minus,
            "j_plus_0": j_plus_0,
            "j_minus_0": j_minus_0,
            "f_prime": f_prime,
            "w_star": w_star,
        }


def compute_held_drive_segment_root(
    world_block: dict[str, Any],
    torque_pnnm: float | int,
) -> dict[str, Decimal]:
    """Independently compute exact 80+ digit segment root & magnitudes for Arms 3 and 5."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC + 10
        rot = world_block["rotor"]
        turned = bool(rot["turned"])
        gamma = world_gamma_rad(rot["drag"])
        tau_x = dec_from_float(torque_pnnm)

        if not turned:
            omega = tau_x / gamma if tau_x != 0 else Decimal(0)
            return {
                "omega": omega,
                "omega_mag": abs(omega),
            }

        pop = world_block["population"]
        ion = world_block["ion"]
        nr = Decimal(int(rot["count"]))
        kbt = world_kbt_pnnm(world_block["temperature_K"])
        theta_step = world_theta_step(int(pop["steps_per_turn"]))
        kappa = dec_from_float(pop["capacity_fmol_s"])
        lam = dec_from_float(pop["load_share"])
        c_p = dec_from_float(ion["start_mM"]["P"])
        c_n = dec_from_float(ion["start_mM"]["N"])
        x_val = (c_n / c_p).ln()

        b_plus = kappa * c_p * N_F / nr
        b_minus = kappa * c_n * N_F / nr
        r = (theta_step * theta_step * gamma) / kbt
        w0 = -(theta_step * tau_x) / kbt

        sol = solve_root_decimal(b_plus, b_minus, r, w0, lam)
        e_bar = compute_e_j(
            abs(sol["j_free"]) * sol["f_prime"],
            abs(sol["j_star"]),
            sol["j_plus"],
            sol["j_minus"],
            CEILING_CONSTANTS,
        )
        omega = theta_step * sol["j_star"]
        w_star = sol["w_star"]
        x_loaded = x_val + w_star
        return {
            "j_star": sol["j_star"],
            "j_star_mag": sol["j_plus"] + sol["j_minus"],
            "j_free": sol["j_free"],
            "j_free_mag": sol["j_plus_0"] + sol["j_minus_0"],
            "j_plus": sol["j_plus"],
            "j_minus": sol["j_minus"],
            "f_prime": sol["f_prime"],
            "e_bar": e_bar,
            "omega": omega,
            "omega_mag": theta_step * (sol["j_plus"] + sol["j_minus"]),
            "w": w_star,
            "w_mag": abs(w0) + r * abs(sol["j_star"]),
            "X": x_loaded,
            "X_mag": abs(x_val) + abs(w0) + r * abs(sol["j_star"]),
        }


def compute_arm4_state_root(
    world_block: dict[str, Any],
    m_fmol: Decimal,
    torque_pnnm: float | int,
) -> dict[str, Decimal]:
    """Compute exact LAWS.md §2-§3, §6 root quantities for an unlocked Arm 4 state m."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC + 10
        ion = world_block["ion"]
        mem = world_block["membrane"]
        pop = world_block["population"]
        rot = world_block["rotor"]

        v_p = dec_from_float(ion["volumes_pL"]["P"])
        v_n = dec_from_float(ion["volumes_pL"]["N"])
        c_p0 = dec_from_float(ion["start_mM"]["P"])
        c_n0 = dec_from_float(ion["start_mM"]["N"])
        z = dec_from_float(ion["valence"])

        n_p = v_p * c_p0 - m_fmol
        n_n = v_n * c_n0 + m_fmol
        if n_p <= 0 or n_n <= 0:
            raise ValueError(f"Arm 4 pool depleted at m={m_fmol}: n_P={n_p}, n_N={n_n}")
        c_p = n_p / v_p
        c_n = n_n / v_n

        c_cap = dec_from_float(mem["capacitance_pF"])
        v0 = dec_from_float(mem["start_voltage_mV"])
        v_pn = v0 - z * FARADAY * m_fmol / c_cap

        kbt = world_kbt_pnnm(world_block["temperature_K"])
        # psi = e * V_PN * 1e-3 / (k_B * T in J) = e * V_PN * 1e18 / (k_B * T in pN*nm)
        psi = (E_CHARGE * v_pn * Decimal("1e18")) / kbt

        kappa = dec_from_float(pop["capacity_fmol_s"])
        lam = dec_from_float(pop["load_share"])
        zeta = dec_from_float(pop["voltage_share"])
        steps_per_turn = int(pop["steps_per_turn"])
        nr = Decimal(int(rot["count"]))
        theta_step = world_theta_step(steps_per_turn)
        gamma = world_gamma_rad(rot["drag"])

        # b+ = kappa * c_P * exp(zeta * z * psi) * n_f / N_r
        # b- = kappa * c_N * exp(-(1 - zeta) * z * psi) * n_f / N_r
        b_plus = kappa * c_p * (zeta * z * psi).exp() * N_F / nr
        b_minus = kappa * c_n * (-(Decimal(1) - zeta) * z * psi).exp() * N_F / nr
        r = (theta_step * theta_step * gamma) / kbt
        tau_x = dec_from_float(torque_pnnm)
        w0 = -(theta_step * tau_x) / kbt

        sol = solve_root_decimal(b_plus, b_minus, r, w0, lam)
        x_val = (c_n / c_p).ln() - z * psi
        return {
            "j_free_fprime": abs(sol["j_free"]) * sol["f_prime"],
            "j_free_fprime_mag": (sol["j_plus_0"] + sol["j_minus_0"]) * sol["f_prime"],
            "j_star": abs(sol["j_star"]),
            "j_star_mag": sol["j_plus"] + sol["j_minus"],
            "j_plus": sol["j_plus"],
            "j_minus": sol["j_minus"],
            "w": abs(sol["w_star"]),
            "w_mag": abs(w0) + r * abs(sol["j_star"]),
            "omega": theta_step * sol["j_star"],
            "x": x_val,
            "w0": w0,
            "r": r,
            "f_prime": sol["f_prime"],
            "j_free": sol["j_free"],
            "j_signed": sol["j_star"],
        }


def compute_e_j(
    j_free_fprime: Decimal,
    j_star_abs: Decimal,
    j_plus: Decimal,
    j_minus: Decimal,
    constants: EngineConstants,
) -> Decimal:
    """Root error bound e_j (CRITERIA.md §1)."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        if constants.bracket_halvings == 52:
            br_scale = TWO_POW_NEG_52_DEC
        else:
            br_scale = Decimal(1) / (Decimal(2) ** constants.bracket_halvings)
        br_term = br_scale * abs(j_free_fprime)
        u_term = U_DEC * (
            Decimal(4) * abs(j_star_abs)
            + (constants.c_forward + Decimal(2)) * j_plus
            + (constants.c_reverse + Decimal(2)) * j_minus
            + (constants.c_net + Decimal(3)) * max(j_plus, j_minus)
        )
        return br_term + u_term


def is_stall_tie(j_plus: Decimal, j_minus: Decimal) -> bool:
    """Stall tie condition: |j+* - j-*| <= 4096 u (j+* + j-*) (CRITERIA.md §1)."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        return abs(j_plus - j_minus) <= Decimal(4096) * U_DEC * (j_plus + j_minus)


def compute_rate_error_coeffs(
    world_block: dict[str, Any],
    torque_pnnm: float | int,
    seg_case: dict[str, Any],
) -> dict[str, dict[str, tuple[Decimal, Decimal]]]:
    """Compute all 5 rate_error coefficients and term-magnitude sums per series.

    Returns ``series -> coeff_name -> (value, term_magnitude_sum)`` for all 8
    turned-rotor series in ``CRITERIA.md §1``.
    """
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        rot = world_block["rotor"]
        pop = world_block["population"]
        ion = world_block["ion"]

        nr = Decimal(int(rot["count"]))
        gamma = world_gamma_rad(rot["drag"])
        theta = world_theta_step(int(pop["steps_per_turn"]))
        lam = dec_from_float(pop["load_share"])
        kbt = world_kbt_pnnm(world_block["temperature_K"])
        r = (theta * theta * gamma) / kbt
        tau_x = dec_from_float(torque_pnnm)
        w0 = -(theta * tau_x) / kbt

        c_p = dec_from_float(ion["start_mM"]["P"])
        c_n = dec_from_float(ion["start_mM"]["N"])
        x_val = (c_n / c_p).ln()
        x_parts = abs(c_p.ln()) + abs(c_n.ln())

        def _as_dec(val: Decimal | str) -> Decimal:
            return val if isinstance(val, Decimal) else dec_from_str(val)

        j_star = _as_dec(seg_case["j_star"])
        j_plus = _as_dec(seg_case["j_plus"])
        j_minus = _as_dec(seg_case["j_minus"])
        e_bar = _as_dec(seg_case["e_bar"])
        w_star = _as_dec(seg_case["w"])
        x_loaded = _as_dec(seg_case["X"])

        abs_j = abs(j_star)
        abs_w = abs(w_star)
        abs_x_loaded = abs(x_loaded)
        w_mag = abs(w0) + r * abs_j
        x_loaded_mag = abs(x_val) + w_mag
        j_max = max(j_plus, j_minus)
        pnnm_to_pj = Decimal("1e-9")
        nr_kbt_pj = nr * kbt * pnnm_to_pj
        nr_over_nf = nr / N_F
        zero = (Decimal(0), Decimal(0))

        tie = is_stall_tie(j_plus, j_minus)

        out: dict[str, dict[str, tuple[Decimal, Decimal]]] = {}

        # theta, omega
        for name in ("theta", "omega"):
            out[name] = {
                "alpha": (theta, theta),
                "beta_plus": zero,
                "beta_minus": zero,
                "beta_net": zero,
                "beta_const": zero,
            }

        # drag_heat
        dh_alpha = nr * gamma * theta * theta * (Decimal(2) * abs_j + e_bar) * pnnm_to_pj
        out["drag_heat"] = {
            "alpha": (dh_alpha, dh_alpha),
            "beta_plus": zero,
            "beta_minus": zero,
            "beta_net": zero,
            "beta_const": zero,
        }

        # external_work
        ew_alpha = nr * abs(tau_x) * theta * pnnm_to_pj
        out["external_work"] = {
            "alpha": (ew_alpha, ew_alpha),
            "beta_plus": zero,
            "beta_minus": zero,
            "beta_net": zero,
            "beta_const": zero,
        }

        # population_work
        pw_alpha = nr_kbt_pj * (abs_w + r * abs_j + r * e_bar)
        pw_alpha_mag = nr_kbt_pj * (w_mag + r * abs_j + r * e_bar)
        pw_bnet = nr_kbt_pj * abs_w * j_max
        pw_bnet_mag = nr_kbt_pj * w_mag * j_max
        pw_bconst = Decimal(13) * nr_kbt_pj * abs_j * w_mag
        out["population_work"] = {
            "alpha": (pw_alpha, pw_alpha_mag),
            "beta_plus": zero,
            "beta_minus": zero,
            "beta_net": (pw_bnet, pw_bnet_mag),
            "beta_const": (pw_bconst, pw_bconst),
        }

        # kinetic_heat
        kh_alpha = nr_kbt_pj * (abs_x_loaded + r * abs_j + r * e_bar)
        kh_alpha_mag = nr_kbt_pj * (x_loaded_mag + r * abs_j + r * e_bar)
        kh_bnet = nr_kbt_pj * abs_x_loaded * j_max
        kh_bnet_mag = nr_kbt_pj * x_loaded_mag * j_max
        kh_bconst = (
            nr_kbt_pj
            * abs_j
            * (Decimal(9) * (abs(x_val) + abs_w) + Decimal(3) * x_parts + Decimal(13) * w_mag)
        )
        kh_bconst_mag = (
            nr_kbt_pj
            * abs_j
            * (Decimal(9) * (abs(x_val) + w_mag) + Decimal(3) * x_parts + Decimal(13) * w_mag)
        )
        out["kinetic_heat"] = {
            "alpha": (kh_alpha, kh_alpha_mag),
            "beta_plus": zero,
            "beta_minus": zero,
            "beta_net": (kh_bnet, kh_bnet_mag),
            "beta_const": (kh_bconst, kh_bconst_mag),
        }

        # forward
        fwd_alpha = nr_over_nf * lam * r * j_plus * (Decimal(1) + Decimal(2) * lam * r * e_bar)
        if not tie and j_plus < j_minus:
            fwd_bp = nr_over_nf * j_plus
            out["forward"] = {
                "alpha": (fwd_alpha, fwd_alpha),
                "beta_plus": (fwd_bp, fwd_bp),
                "beta_minus": zero,
                "beta_net": zero,
                "beta_const": zero,
            }
        else:
            fwd_bm = nr_over_nf * j_minus
            fwd_bn = nr_over_nf * j_plus
            out["forward"] = {
                "alpha": (fwd_alpha, fwd_alpha),
                "beta_plus": zero,
                "beta_minus": (fwd_bm, fwd_bm),
                "beta_net": (fwd_bn, fwd_bn),
                "beta_const": zero,
            }

        # reverse
        one_minus_lam = Decimal(1) - lam
        rev_alpha = (
            nr_over_nf
            * one_minus_lam
            * r
            * j_minus
            * (Decimal(1) + Decimal(2) * one_minus_lam * r * e_bar)
        )
        if not tie and j_minus < j_plus:
            rev_bm = nr_over_nf * j_minus
            out["reverse"] = {
                "alpha": (rev_alpha, rev_alpha),
                "beta_plus": zero,
                "beta_minus": (rev_bm, rev_bm),
                "beta_net": zero,
                "beta_const": zero,
            }
        else:
            rev_bp = nr_over_nf * j_plus
            rev_bn = nr_over_nf * j_minus
            out["reverse"] = {
                "alpha": (rev_alpha, rev_alpha),
                "beta_plus": (rev_bp, rev_bp),
                "beta_minus": zero,
                "beta_net": (rev_bn, rev_bn),
                "beta_const": zero,
            }

        return out


def eval_rate_error(
    coeffs_for_series: dict[str, tuple[Decimal, Decimal]],
    e_j: Decimal,
    constants: EngineConstants,
) -> Decimal:
    """Evaluate E_{y,k} = alpha*e_j + (beta_+*c_+ + beta_-*c_- + beta_net*c_net + beta_const)*u."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        alpha = coeffs_for_series["alpha"][0]
        bp = coeffs_for_series["beta_plus"][0]
        bm = coeffs_for_series["beta_minus"][0]
        bn = coeffs_for_series["beta_net"][0]
        bc = coeffs_for_series["beta_const"][0]
        return (
            alpha * e_j
            + (bp * constants.c_forward + bm * constants.c_reverse + bn * constants.c_net + bc)
            * U_DEC
        )


def held_drive_segment_rates(
    world_block: dict[str, Any],
    torque_pnnm: float | int,
    seg_case: dict[str, Any],
) -> dict[str, Decimal]:
    """Exact readout rates on a held-drive segment (LAWS.md §4, §7)."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        rot = world_block["rotor"]
        nr = Decimal(int(rot["count"]))
        gamma = world_gamma_rad(rot["drag"])
        tau_x = dec_from_float(torque_pnnm)

        def _as_dec(val: Decimal | str) -> Decimal:
            return val if isinstance(val, Decimal) else dec_from_str(val)

        omega = _as_dec(seg_case["omega"])
        pnnm_to_pj = Decimal("1e-9")

        rates: dict[str, Decimal] = {
            "theta": omega,
            "omega": omega,
            "drag_heat": nr * gamma * omega * omega * pnnm_to_pj,
            "external_work": nr * tau_x * omega * pnnm_to_pj,
        }
        if rot["turned"]:
            kbt = world_kbt_pnnm(world_block["temperature_K"])
            j_star = _as_dec(seg_case["j_star"])
            j_plus = _as_dec(seg_case["j_plus"])
            j_minus = _as_dec(seg_case["j_minus"])
            w_star = _as_dec(seg_case["w"])
            x_loaded = _as_dec(seg_case["X"])
            nr_over_nf = nr / N_F
            rates["population_work"] = nr * kbt * j_star * w_star * pnnm_to_pj
            rates["kinetic_heat"] = -nr * kbt * j_star * x_loaded * pnnm_to_pj
            rates["forward"] = j_plus * nr_over_nf
            rates["reverse"] = j_minus * nr_over_nf
        return rates


def precompute_held_drive_segment_data(
    world_block: dict[str, Any],
    case_entry: dict[str, Any],
    constants: EngineConstants,
) -> dict[str, Any]:
    """Precompute schedule segments and per-segment rate-error bounds E_{y,k} once per run."""
    turned = bool(world_block["rotor"]["turned"])
    segments = merged_schedule_segments(
        world_block["torque_pN_nm"], world_block["lock"], world_block["end_s"]
    )
    case_segs = case_entry["segments"]
    if len(case_segs) != len(segments):
        raise ValueError(f"Segment count mismatch: schedule={len(segments)}, case={len(case_segs)}")

    seg_e_j: list[Decimal] = []
    seg_e_y: list[dict[str, Decimal]] = []
    seg_one_way_meta: list[tuple[Decimal, Decimal, Decimal, bool]] = []
    if turned:
        with localcontext() as ctx:
            ctx.prec = CALC_PREC
            for seg, cseg in zip(segments, case_segs, strict=True):
                jp = dec_from_str(cseg["j_plus"])
                jm = dec_from_str(cseg["j_minus"])
                j_net = dec_from_str(cseg["j_star"])
                j_free_fp = abs(dec_from_str(cseg["j_free"])) * dec_from_str(cseg["f_prime"])
                e_j = compute_e_j(j_free_fp, abs(j_net), jp, jm, constants)
                coeffs = compute_rate_error_coeffs(world_block, seg["torque"], cseg)
                seg_e_j.append(e_j)
                seg_e_y.append(
                    {sn: eval_rate_error(cm, e_j, constants) for sn, cm in coeffs.items()}
                )
                seg_one_way_meta.append((jp, jm, j_net, is_stall_tie(jp, jm)))

    return {
        "turned": turned,
        "segments": segments,
        "case_segs": case_segs,
        "seg_e_j": seg_e_j,
        "seg_e_y": seg_e_y,
        "seg_one_way_meta": seg_one_way_meta,
    }


def compute_held_drive_r_tolerance(
    world_block: dict[str, Any],
    case_entry: dict[str, Any],
    series_name: str,
    t_val: float | int,
    step_s: float | int,
    scale_dec: Decimal,
    acc_dec: Decimal,
    constants: EngineConstants,
    *,
    precomputed: dict[str, Any] | None = None,
) -> Decimal:
    """Compute v3 class-R tolerance e_y(t) on Arms 3 and 5 (CRITERIA.md §1)."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        pdata = precomputed or precompute_held_drive_segment_data(
            world_block, case_entry, constants
        )
        turned = pdata["turned"]
        segments = pdata["segments"]
        case_segs = pdata["case_segs"]

        if series_name == "omega":
            seg = segment_for_time(segments, t_val)
            if not turned:
                return K_OMEGA * U_DEC * scale_dec + acc_dec
            theta = world_theta_step(int(world_block["population"]["steps_per_turn"]))
            e_j = pdata["seg_e_j"][seg["index"]]
            return theta * e_j + K_OMEGA * U_DEC * scale_dec + acc_dec

        s_steps = exact_step_count(t_val, step_s)
        if s_steps is None:
            raise ValueError(f"Output time {t_val} not on step grid h={step_s}")

        if series_name == "cycle_one_way_gap_relative":
            return compute_held_drive_e_gap(
                world_block, case_segs, segments, t_val, step_s, constants
            )

        # Accumulated series: sum_k dt_k E_{y,k} + K_y (S + 1) u s_y(t) + reversal + a_y(t).
        rate_err_sum = Decimal(0)
        if turned:
            for seg, e_y_map in zip(segments, pdata["seg_e_y"], strict=True):
                dt_k = segment_overlap(seg, t_val)
                if dt_k > 0:
                    rate_err_sum += dt_k * e_y_map[series_name]

        if series_name in ("forward", "reverse"):
            strictly_smaller_all = True
            first_sign = 0
            reversed_flag = False
            s_r = 0
            c_cur = Decimal(0)
            c_max = Decimal(0)
            nr_over_nf = Decimal(int(world_block["rotor"]["count"])) / N_F
            h_frac = Fraction(str(step_s))
            t_frac = Fraction(str(t_val))

            for seg, (jp, jm, j_net, tie) in zip(segments, pdata["seg_one_way_meta"], strict=True):
                lo = seg["from_frac"]
                hi = min(seg["to_frac"], t_frac)
                if hi <= lo:
                    continue
                dt_frac = hi - lo
                dt_dec = Decimal(dt_frac.numerator) / Decimal(dt_frac.denominator)

                if series_name == "forward":
                    is_strict_small = (not tie) and (jp < jm)
                    is_larger = tie or (jp > jm)
                else:
                    is_strict_small = (not tie) and (jm < jp)
                    is_larger = tie or (jm > jp)
                if not is_strict_small:
                    strictly_smaller_all = False

                seg_sign = 1 if j_net > 0 else (-1 if j_net < 0 else 0)
                if seg_sign != 0:
                    if first_sign == 0:
                        first_sign = seg_sign
                    elif seg_sign != first_sign:
                        reversed_flag = True

                if reversed_flag and is_larger:
                    steps_seg = dt_frac / h_frac
                    if steps_seg.denominator != 1:
                        raise ValueError("Segment overlap does not divide step_s")
                    s_r += steps_seg.numerator

                c_cur += (j_net * nr_over_nf) * dt_dec
                if abs(c_cur) > c_max:
                    c_max = abs(c_cur)

            k_y = K_SMALL if strictly_smaller_all else K_LARGE
            rev_term = Decimal(2) * Decimal(s_r + 1) * U_DEC * c_max if s_r > 0 else Decimal(0)
            return (
                rate_err_sum + k_y * Decimal(s_steps + 1) * U_DEC * scale_dec + rev_term + acc_dec
            )

        return rate_err_sum + K_ACC * Decimal(s_steps + 1) * U_DEC * scale_dec + acc_dec


def compute_held_drive_e_gap(
    world_block: dict[str, Any],
    case_segs: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    t_val: float | int,
    step_s: float | int,
    constants: EngineConstants,
) -> Decimal:
    """Compute e_gap(t) for cycle_one_way_gap_relative on Arms 3 and 5 (CRITERIA.md §1)."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        t_frac = Fraction(str(t_val))
        h_dec = dec_from_float(step_s)
        nr_over_nf = Decimal(int(world_block["rotor"]["count"])) / N_F

        c_cur = Decimal(0)
        e_gap_max = Decimal(0)
        for seg, cseg in zip(segments, case_segs, strict=True):
            if seg["from_frac"] >= t_frac:
                break
            lo = seg["from_frac"]
            hi = min(seg["to_frac"], t_frac)
            dt_frac = hi - lo
            dt_dec = Decimal(dt_frac.numerator) / Decimal(dt_frac.denominator)

            j_plus_fmol = dec_from_str(cseg["j_plus"]) * nr_over_nf
            j_minus_fmol = dec_from_str(cseg["j_minus"]) * nr_over_nf
            j_net_fmol = dec_from_str(cseg["j_star"]) * nr_over_nf

            c_start = c_cur
            c_end = c_cur + j_net_fmol * dt_dec
            c_cur = c_end

            denom = j_plus_fmol + j_minus_fmol
            if denom > 0:
                c_max_k = max(abs(c_start), abs(c_end))
                term1 = (
                    constants.c_forward * j_plus_fmol
                    + constants.c_reverse * j_minus_fmol
                    + constants.c_net * max(j_plus_fmol, j_minus_fmol)
                ) / denom
                term3 = (Decimal(2) * (c_max_k + h_dec * abs(j_net_fmol))) / (h_dec * denom)
                val = U_DEC * (term1 + Decimal(18) + term3)
                if val > e_gap_max:
                    e_gap_max = val
        return e_gap_max


def arm6_eb_coeffs(
    drive_kbt: float | int,
    load_kbt: float | int,
    rate_per_s: float | int,
) -> tuple[Decimal, Decimal]:
    """Precompute (quad_coeff, lin_coeff) for Arm 6 v3 e_b(n^+, n^-) once per world."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        a_dec = dec_from_float(drive_kbt)
        w_dec = dec_from_float(load_kbt)
        k0_dec = dec_from_float(rate_per_s)
        ln_k0_abs = abs(ln_dec(k0_dec))
        quad_coeff = Decimal("0.5") * U_DEC * abs(a_dec - w_dec)
        lin_coeff = U_DEC * (
            Decimal(10) * (abs(a_dec) + abs(w_dec))
            + Decimal(4) * LN_X_POOL_ABS
            + Decimal(4) * ln_k0_abs
            + Decimal(34)
        )
        return quad_coeff, lin_coeff


def compute_arm6_e_b(
    n_plus: int,
    n_minus: int,
    drive_kbt: float | int,
    load_kbt: float | int,
    rate_per_s: float | int,
) -> Decimal:
    """Updated v3 sequential running-sum + per-event bound e_b(n^+, n^-) (CRITERIA.md §3.5)."""
    quad_coeff, lin_coeff = arm6_eb_coeffs(drive_kbt, load_kbt, rate_per_s)
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        n_tot = Decimal(n_plus + n_minus)
        return n_tot * (n_tot + Decimal(1)) * quad_coeff + (n_tot + Decimal(1)) * lin_coeff


def expected_series_for_world(world_block: dict[str, Any], arm: int) -> list[str]:
    """Return the registered READOUTS.md §1 + v3 series list for an Arms 3-5 world."""
    if arm == 6 or "register" in world_block:
        return []
    series = ["theta", "omega", "drag_heat", "external_work"]
    if world_block["rotor"]["turned"]:
        series.extend(
            [
                "population_work",
                "kinetic_heat",
                "forward",
                "reverse",
                "cycle_one_way_gap_relative",
            ]
        )
    if arm == 4 or (world_block.get("ion") and not world_block["ion"]["held"]):
        series.extend(["n_P", "n_N", "V_PN"])
    return series


def structural_class(
    world_block: dict[str, Any],
    arm: int,
    series_name: str,
    t_val: float | int,
    *,
    segments: list[dict[str, Any]] | None = None,
) -> str:
    """Compute the structural class (E, R, or S) per SPEC.md §4 and v3 CRITERIA.md §4."""
    tf = Fraction(str(t_val))
    accumulated = {
        "theta",
        "drag_heat",
        "external_work",
        "population_work",
        "kinetic_heat",
        "forward",
        "reverse",
        "cycle_one_way_gap_relative",
    }

    if tf == 0 and series_name in accumulated:
        return "E"

    turned = bool(world_block["rotor"]["turned"])
    # Up to a world's first non-zero torque: external_work is E for all worlds, and
    # for a free rotor (turned=false), theta and drag_heat are also identically 0 (class E).
    if series_name == "external_work" or (not turned and series_name in ("theta", "drag_heat")):
        torque_sched = world_block["torque_pN_nm"]
        first_nz: Fraction | None = None
        for tk, vk in torque_sched:
            if float(vk) != 0.0:
                first_nz = Fraction(str(tk))
                break
        if first_nz is None or tf <= first_nz:
            return "E"

    if series_name == "drag_heat" and float(world_block["rotor"]["drag"]["value"]) == 0.0:
        return "E"

    if series_name == "omega":
        segs = (
            segments
            if segments is not None
            else merged_schedule_segments(
                world_block["torque_pN_nm"], world_block["lock"], world_block["end_s"]
            )
        )
        seg = segment_for_time(segs, t_val)
        if seg["lock"] == 1:
            return "E"
        if (not turned) and float(seg["torque"]) == 0.0:
            return "E"

    if arm == 4:
        if tf == 0:
            return "R"
        return "S"
    return "R"
