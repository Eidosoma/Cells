"""Pure-stdlib high-precision mathematical core for rotary-load-v3 references.

Strict rules:
- Zero imports of `cells` or third-party numerical packages (stdlib only).
- NEVER compute derived `Decimal` constants at module import time under Python's
  28-digit default `Decimal` context. All derived `Decimal` constants are
  computed inside explicit `localcontext(prec=...)` blocks with `prec >= 70`.
- Every declared numeric literal from `worlds.json` / `inputs_invented.json` is
  read as the exact value of its nearest IEEE-754 binary64 double.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from typing import Any

# ---------------------------------------------------------------------------
# String literals ONLY at module import time (no derived Decimal arithmetic!)
# ---------------------------------------------------------------------------

PI_100_STR = (
    "3.14159265358979323846264338327950288419716939937510"
    "58209749445923078164062862089986280348253421170679"
)

# SI defining constants (exact by definition, LAWS.md §0)
N_A_STR = "6.02214076e23"
K_B_STR = "1.380649e-23"
E_CHARGE_STR = "1.602176634e-19"
N_F_STR = "602214076"
X_POOL_STR = "602.214076"

# Engine-constant ceilings (CRITERIA.md §1)
CEILING_L_BR = 52
CEILING_C_PLUS = 1024
CEILING_C_MINUS = 1024
CEILING_C_NET = 1024
CEILING_K4 = 64 + CEILING_C_PLUS + CEILING_C_MINUS + CEILING_C_NET  # 3136

K_ACC = 32
K_OMEGA = 8
K_SMALL = 6
K_LARGE = 20

# Canonical series lists
TURNED_PHYSICAL_SERIES = [
    "theta",
    "omega",
    "drag_heat",
    "external_work",
    "population_work",
    "kinetic_heat",
    "forward",
    "reverse",
]
FREE_PHYSICAL_SERIES = [
    "theta",
    "omega",
    "drag_heat",
    "external_work",
]
ARM4_PHYSICAL_SERIES = [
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
]
GAP_SERIES = "cycle_one_way_gap_relative"

RATE_ERROR_TURNED_KEYS = sorted(TURNED_PHYSICAL_SERIES)
RATE_ERROR_FREE_KEYS = sorted(FREE_PHYSICAL_SERIES)
RATE_ERROR_COEFF_KEYS = ("alpha", "beta_plus", "beta_minus", "beta_net", "beta_const")


def assert_no_cells_imports() -> None:
    """Assert that no `cells` module has been imported."""
    cells_imports = [m for m in sys.modules if m == "cells" or m.startswith("cells.")]
    if cells_imports:
        raise RuntimeError(f"Code-blindness firewall violated: cells imported: {cells_imports}")


def d_float(val: float | int) -> Decimal:
    """Exact Decimal value of the nearest IEEE-754 binary64 double."""
    return Decimal.from_float(float(val))


def d_frac(fr: Fraction, prec: int = 80) -> Decimal:
    """Convert an exact Fraction to Decimal inside `localcontext(prec=prec)`."""
    with localcontext() as ctx:
        ctx.prec = prec
        return Decimal(fr.numerator) / Decimal(fr.denominator)


def fmt40(val: Decimal) -> str:
    """Format a Decimal to 40 significant digits ('0' for exact zero)."""
    if val == 0:
        return "0"
    with localcontext() as ctx:
        ctx.prec = 40
        ctx.rounding = ROUND_HALF_EVEN
        q = +val
        return f"{q:.39e}"


def fmt3_up(val: Decimal) -> str:
    """Format a non-negative bound to 3 significant digits rounded UP ('0' for zero)."""
    if val < 0:
        raise ValueError(f"Bound must be non-negative, got {val}")
    if val == 0:
        return "0"
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = ROUND_CEILING
        q = +val
        return f"{q:.2e}"


def _arctan_inv_int(m: int, work_prec: int) -> Decimal:
    """Compute arctan(1/m) for integer m >= 2 via Taylor series in `work_prec`."""
    with localcontext() as ctx:
        ctx.prec = work_prec
        m_dec = Decimal(m)
        m2 = m_dec * m_dec
        term = Decimal(1) / m_dec
        total = term
        k = 1
        eps = Decimal(1).scaleb(-(work_prec - 2))
        while True:
            term = -term / m2
            contrib = term / Decimal(2 * k + 1)
            if abs(contrib) < eps:
                break
            total += contrib
            k += 1
        return total


def compute_pi_machin(prec: int) -> Decimal:
    """Compute pi to `prec` digits via Machin's formula inside `localcontext`."""
    if prec < 70:
        raise ValueError(f"Precision must be >= 70, got {prec}")
    work_prec = prec + 12
    with localcontext() as ctx:
        ctx.prec = work_prec
        pi_hi = Decimal(4) * (
            Decimal(4) * _arctan_inv_int(5, work_prec) - _arctan_inv_int(239, work_prec)
        )
    with localcontext() as ctx:
        ctx.prec = prec
        ctx.rounding = ROUND_HALF_EVEN
        return +pi_hi


@dataclass(frozen=True)
class Constants:
    """All SI and derived Decimal constants computed inside `localcontext(prec=prec)`."""

    prec: int
    N_A: Decimal
    K_B: Decimal
    E_CHARGE: Decimal
    N_F: Decimal
    X_POOL: Decimal
    C_STD_MM: Decimal
    PN_NM_TO_PJ: Decimal
    J_TO_PN_NM: Decimal
    MV_TO_V: Decimal
    PI: Decimal
    TWO_PI: Decimal
    U: Decimal
    TWO_POW_NEG_52: Decimal
    TWO_POW_NEG_20: Decimal
    R_GAS: Decimal
    F_CONST: Decimal
    SQRT2: Decimal
    GAMMA_ARS: Decimal
    DELTA_ARS: Decimal
    LN_X_POOL: Decimal


@lru_cache(maxsize=8)
def make_constants(prec: int = 80) -> Constants:
    """Compute ALL derived Decimal constants strictly inside `localcontext(prec=prec)`."""
    if prec < 70:
        raise ValueError(f"Mandatory >= 70-digit Decimal precision violated: prec={prec}")
    pi_val = compute_pi_machin(prec)
    with localcontext() as ctx:
        ctx.prec = prec
        ctx.rounding = ROUND_HALF_EVEN
        n_a = Decimal(N_A_STR)
        k_b = Decimal(K_B_STR)
        e_ch = Decimal(E_CHARGE_STR)
        n_f = Decimal(N_F_STR)
        x_pool = Decimal(X_POOL_STR)
        c_std = Decimal(1)
        pn_nm_to_pj = Decimal("1e-9")
        j_to_pn_nm = Decimal("1e21")
        mv_to_v = Decimal("1e-3")

        two_pi = Decimal(2) * pi_val
        u = Decimal(1) / Decimal(1 << 53)
        two_pow_neg_52 = Decimal(1) / Decimal(1 << 52)
        two_pow_neg_20 = Decimal(1) / Decimal(1 << 20)
        r_gas = n_a * k_b
        f_const = n_a * e_ch
        sqrt2 = Decimal(2).sqrt()
        gamma_ars = Decimal(1) - Decimal(1) / sqrt2
        delta_ars = Decimal(1) - Decimal(1) / (Decimal(2) * gamma_ars)
        ln_x_pool = x_pool.ln()

        return Constants(
            prec=prec,
            N_A=n_a,
            K_B=k_b,
            E_CHARGE=e_ch,
            N_F=n_f,
            X_POOL=x_pool,
            C_STD_MM=c_std,
            PN_NM_TO_PJ=pn_nm_to_pj,
            J_TO_PN_NM=j_to_pn_nm,
            MV_TO_V=mv_to_v,
            PI=pi_val,
            TWO_PI=two_pi,
            U=u,
            TWO_POW_NEG_52=two_pow_neg_52,
            TWO_POW_NEG_20=two_pow_neg_20,
            R_GAS=r_gas,
            F_CONST=f_const,
            SQRT2=sqrt2,
            GAMMA_ARS=gamma_ars,
            DELTA_ARS=delta_ars,
            LN_X_POOL=ln_x_pool,
        )


@dataclass(frozen=True)
class ThermalParams:
    T: Decimal
    kBT_J: Decimal
    kBT_pNnm: Decimal
    RT_pJ_fmol: Decimal
    e_mV_over_kBT: Decimal


def make_thermal(consts: Constants, temperature_K: float) -> ThermalParams:
    """Temperature-dependent derived constants strictly inside `localcontext(prec=consts.prec)`."""
    with localcontext() as ctx:
        ctx.prec = consts.prec
        t_val = d_float(temperature_K)
        kbt_j = consts.K_B * t_val
        kbt_pnnm = kbt_j * consts.J_TO_PN_NM
        rt_pj_fmol = consts.R_GAS * t_val * Decimal("1e-3")
        e_mv_over_kbt = (consts.E_CHARGE * consts.MV_TO_V) / kbt_j
        return ThermalParams(
            T=t_val,
            kBT_J=kbt_j,
            kBT_pNnm=kbt_pnnm,
            RT_pJ_fmol=rt_pj_fmol,
            e_mV_over_kBT=e_mv_over_kbt,
        )


def parse_drag(drag_dict: dict[str, Any], consts: Constants) -> Decimal:
    """Convert declared drag dict {'value', 'per'} to pN*nm*s/rad."""
    with localcontext() as ctx:
        ctx.prec = consts.prec
        val = d_float(drag_dict["value"])
        per = drag_dict["per"]
        if per == "rad_per_s":
            return val
        if per == "Hz":
            return val / consts.TWO_PI
        raise ValueError(f"Unknown drag unit per={per!r}")


# ---------------------------------------------------------------------------
# Lambert W (principal branch W_0 on positive arguments) in arbitrary precision
# ---------------------------------------------------------------------------


def lambert_w0_from_ln(ln_u: Decimal, prec: int = 80) -> Decimal:
    """Compute principal Lambert W(exp(ln_u)) > 0 without overflow for any real ln_u."""
    work_prec = prec + 10
    with localcontext() as ctx:
        ctx.prec = work_prec
        tol = Decimal(1).scaleb(-(prec + 2))
        if ln_u < Decimal(8):
            u = ln_u.exp()
            if u == 0:
                return Decimal(0)
            # Good float seed
            u_f = float(u)
            if u_f < 1.0:
                w = Decimal.from_float(u_f / (1.0 + u_f))
            else:
                l1 = math.log(u_f)
                l2 = math.log(l1) if l1 > 1.0 else 0.0
                w = Decimal.from_float(max(1e-300, l1 - l2 + (l2 / l1 if l1 > 1.0 else 0.0)))
            if w <= 0:
                w = u / (Decimal(1) + u)
            for _ in range(100):
                ew = w.exp()
                f = w * ew - u
                if abs(f) <= tol * (abs(w * ew) + abs(u)):
                    break
                wp1 = w + Decimal(1)
                denom = ew * wp1 - (w + Decimal(2)) * f / (Decimal(2) * wp1)
                dw = f / denom
                w -= dw
                if abs(dw) <= tol * max(abs(w), Decimal(1)):
                    break
        else:
            # Solve g(W) = W + ln(W) - ln_u = 0 (never overflows!)
            l1 = ln_u
            l2 = l1.ln()
            w = l1 - l2 + l2 / l1
            for _ in range(100):
                g = w + w.ln() - ln_u
                if abs(g) <= tol * (abs(w) + abs(ln_u)):
                    break
                gp = Decimal(1) + Decimal(1) / w
                gpp = -Decimal(1) / (w * w)
                dw = g / (gp - (g * gpp) / (Decimal(2) * gp))
                w -= dw
                if abs(dw) <= tol * abs(w):
                    break
    with localcontext() as ctx:
        ctx.prec = prec
        return +w


# ---------------------------------------------------------------------------
# Rotary-loop root solver (LAWS.md §3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RootResult:
    j_star: Decimal
    j_free: Decimal
    j_plus: Decimal
    j_minus: Decimal
    f_prime: Decimal
    w_star: Decimal
    X_star: Decimal
    residual: Decimal
    lo: Decimal
    hi: Decimal


def _float_root_seed(bp: float, bm: float, lam: float, w0: float, r: float, x: float) -> float:
    """Fast binary64 initial guess inside the exact root bracket."""
    j_free = bp * math.exp(-lam * w0) - bm * math.exp((1.0 - lam) * w0)
    if r == 0.0 or j_free == 0.0:
        return j_free
    bound = -(x + w0) / r
    if j_free > 0.0:
        lo, hi = 0.0, min(j_free, bound)
    else:
        lo, hi = max(j_free, bound), 0.0
    j = 0.5 * (lo + hi)
    for _ in range(80):
        w = w0 + r * j
        jp = bp * math.exp(-lam * w)
        jm = bm * math.exp((1.0 - lam) * w)
        fj = j - (jp - jm)
        if fj < 0.0:
            lo = j
        elif fj > 0.0:
            hi = j
        else:
            return j
        fp = 1.0 + r * (lam * jp + (1.0 - lam) * jm)
        cand = j - fj / fp
        if lo < cand < hi:
            if abs(cand - j) <= 1e-15 * max(abs(cand), 1e-300):
                return cand
            j = cand
        else:
            j = 0.5 * (lo + hi)
        if hi - lo <= 1e-15 * max(abs(j), 1e-300):
            return j
    return j


def solve_root_bracketed(
    bp: Decimal,
    bm: Decimal,
    lam: Decimal,
    w0: Decimal,
    r: Decimal,
    x: Decimal,
    prec: int = 80,
    j_hint: Decimal | None = None,
) -> RootResult:
    """Solve f(j) = j - bp*exp(-lam*(w0+r*j)) + bm*exp((1-lam)*(w0+r*j)) = 0.

    Uses safeguarded Halley/Newton inside the strict monotonic bracket
    between 0 and j_free (clamped by -(x+w0)/r when r > 0).
    """
    work_prec = prec + 6
    with localcontext() as ctx:
        ctx.prec = work_prec
        one = Decimal(1)
        half = Decimal("0.5")
        oml = one - lam
        is_lam0 = lam == 0
        is_lam1 = lam == one
        is_lam_half = lam == half

        def _exp_pair(w_val: Decimal) -> tuple[Decimal, Decimal]:
            if is_lam0:
                return one, w_val.exp()
            if is_lam1:
                return (-w_val).exp(), one
            if is_lam_half:
                ep = (half * w_val).exp()
                return one / ep, ep
            return (-lam * w_val).exp(), (oml * w_val).exp()

        ef0, er0 = _exp_pair(w0)
        j_free = bp * ef0 - bm * er0
        if r == 0 or j_free == 0:
            j_star = j_free
            w_star = w0
            jp = bp * ef0
            jm = bm * er0
            fp = one + r * (lam * jp + oml * jm)
            res = j_star - (jp - jm)
            lo = min(Decimal(0), j_free)
            hi = max(Decimal(0), j_free)
        else:
            bound = -(x + w0) / r
            if j_free > 0:
                lo = Decimal(0)
                hi = min(j_free, bound)
            else:
                lo = max(j_free, bound)
                hi = Decimal(0)

            # Warm start strictly inside (lo, hi)
            if j_hint is not None and lo < j_hint < hi:
                j = j_hint
            else:
                try:
                    jf = _float_root_seed(
                        float(bp), float(bm), float(lam), float(w0), float(r), float(x)
                    )
                    j = Decimal.from_float(jf)
                except (OverflowError, ValueError):
                    j = (lo + hi) / Decimal(2)
                if not (lo < j < hi):
                    j = (lo + hi) / Decimal(2)

            tol = Decimal(1).scaleb(-(prec + 1))
            two = Decimal(2)
            r2 = r * r
            lam2 = lam * lam
            oml2 = oml * oml

            for _ in range(300):
                w = w0 + r * j
                ef, er = _exp_pair(w)
                jp = bp * ef
                jm = bm * er
                fj = j - (jp - jm)
                scale = abs(j) + jp + jm
                if abs(fj) <= tol * scale:
                    break
                if fj < 0:
                    lo = j
                else:
                    hi = j
                fp = one + r * (lam * jp + oml * jm)
                fpp = r2 * (-lam2 * jp + oml2 * jm)
                # Safeguarded Halley step (cubic convergence!)
                denom = fp - (fj * fpp) / (two * fp)
                if denom > 0:
                    cand = j - fj / denom
                else:
                    cand = j - fj / fp
                if lo < cand < hi:
                    j = cand
                else:
                    cand_n = j - fj / fp
                    if lo < cand_n < hi:
                        j = cand_n
                    else:
                        j = (lo + hi) / two
                if hi - lo <= tol * max(abs(j), scale):
                    break

            j_star = j
            w_star = w0 + r * j_star
            ef, er = _exp_pair(w_star)
            jp = bp * ef
            jm = bm * er
            fp = one + r * (lam * jp + oml * jm)
            res = j_star - (jp - jm)

        x_star = x + w_star

    with localcontext() as ctx:
        ctx.prec = prec
        return RootResult(
            j_star=+j_star,
            j_free=+j_free,
            j_plus=+jp,
            j_minus=+jm,
            f_prime=+fp,
            w_star=+w_star,
            X_star=+x_star,
            residual=+res,
            lo=+lo,
            hi=+hi,
        )


def solve_root_closed_form(
    bp: Decimal,
    bm: Decimal,
    lam: Decimal,
    w0: Decimal,
    r: Decimal,
    prec: int = 80,
) -> Decimal | None:
    """Closed-form root (LAWS.md §3) at gamma = 0, lambda = 0, or lambda = 1."""
    work_prec = prec + 12
    with localcontext() as ctx:
        ctx.prec = work_prec
        one = Decimal(1)
        if r == 0:
            j = bp * (-lam * w0).exp() - bm * ((one - lam) * w0).exp()
        elif lam == 0:
            # j* = b+ - W(r * b- * exp(w0 + r * b+)) / r
            if bm == 0:
                j = bp
            else:
                ln_u = (r * bm).ln() + w0 + r * bp
                w_val = lambert_w0_from_ln(ln_u, work_prec)
                j = bp - w_val / r
        elif lam == one:
            # j* = W(r * b+ * exp(r * b- - w0)) / r - b-
            if bp == 0:
                j = -bm
            else:
                ln_u = (r * bp).ln() + r * bm - w0
                w_val = lambert_w0_from_ln(ln_u, work_prec)
                j = w_val / r - bm
        else:
            return None
    with localcontext() as ctx:
        ctx.prec = prec
        return +j


def solve_p4_root(
    bp: Decimal,
    bm: Decimal,
    lam: Decimal,
    w0: Decimal,
    r: Decimal,
    prec: int = 80,
) -> Decimal:
    """Solve P4 planted root: j = (b+ - b-) * exp(-lam * (w0 + r * j))."""
    work_prec = prec + 12
    with localcontext() as ctx:
        ctx.prec = work_prec
        diff = bp - bm
        if r == 0 or lam == 0 or diff == 0:
            j = diff * (-lam * w0).exp()
        else:
            # lam * r * j * exp(lam * r * j) = lam * r * diff * exp(-lam * w0)
            lr = lam * r
            if diff > 0:
                ln_u = (lr * diff).ln() - lam * w0
                j = lambert_w0_from_ln(ln_u, work_prec) / lr
            else:
                # Bracketed Newton for negative diff
                j0 = diff * (-lam * w0).exp()
                lo, hi = min(Decimal(0), j0), max(Decimal(0), j0)
                j = (lo + hi) / Decimal(2)
                tol = Decimal(1).scaleb(-(prec + 3))
                for _ in range(300):
                    e = (-lam * (w0 + r * j)).exp()
                    f = j - diff * e
                    if abs(f) <= tol * (abs(j) + abs(diff * e)):
                        break
                    if f < 0:
                        lo = j
                    else:
                        hi = j
                    fp = Decimal(1) + lam * r * diff * e
                    cand = j - f / fp if fp != 0 else (lo + hi) / Decimal(2)
                    j = cand if lo < cand < hi else (lo + hi) / Decimal(2)
    with localcontext() as ctx:
        ctx.prec = prec
        return +j


# ---------------------------------------------------------------------------
# Tolerance formulas (CRITERIA.md §1)
# ---------------------------------------------------------------------------


def compute_e_j(
    consts: Constants,
    j_free: Decimal,
    f_prime: Decimal,
    j_star: Decimal,
    j_plus: Decimal,
    j_minus: Decimal,
    l_br: int = CEILING_L_BR,
    c_plus: int = CEILING_C_PLUS,
    c_minus: int = CEILING_C_MINUS,
    c_net: int = CEILING_C_NET,
) -> Decimal:
    """Root error bound e_j (CRITERIA.md §1)."""
    with localcontext() as ctx:
        ctx.prec = consts.prec
        two_neg_lbr = Decimal(1) / Decimal(1 << l_br)
        term_br = two_neg_lbr * abs(j_free) * f_prime
        term_u = consts.U * (
            Decimal(4) * abs(j_star)
            + Decimal(c_plus + 2) * j_plus
            + Decimal(c_minus + 2) * j_minus
            + Decimal(c_net + 3) * max(j_plus, j_minus)
        )
        return term_br + term_u


def is_stall_tie(consts: Constants, j_plus: Decimal, j_minus: Decimal) -> bool:
    """Stall tie condition: |j+ - j-| <= 4096 * u * (j+ + j-)."""
    with localcontext() as ctx:
        ctx.prec = consts.prec
        return abs(j_plus - j_minus) <= Decimal(4096) * consts.U * (j_plus + j_minus)


def compute_rate_error_coeffs(
    consts: Constants,
    thermal: ThermalParams,
    theta_step: Decimal,
    gamma: Decimal,
    tau_x: Decimal,
    n_r: Decimal,
    lam: Decimal,
    r: Decimal,
    w0: Decimal,
    x: Decimal,
    c_p: Decimal,
    c_n: Decimal,
    root: RootResult,
    e_bar: Decimal,
) -> dict[str, dict[str, Decimal]]:
    """All 5 rate-error coefficients {alpha, beta_plus, beta_minus, beta_net, beta_const}
    for all 8 turned-rotor series (CRITERIA.md §1).
    """
    with localcontext() as ctx:
        ctx.prec = consts.prec
        zero = Decimal(0)
        one = Decimal(1)
        two = Decimal(2)
        kbt = thermal.kBT_pNnm
        scale_e = n_r * kbt * consts.PN_NM_TO_PJ
        nr_over_nf = n_r / consts.N_F
        j_abs = abs(root.j_star)
        jp = root.j_plus
        jm = root.j_minus
        j_max = max(jp, jm)
        w_abs = abs(root.w_star)
        x_abs = abs(x)
        cap_x_abs = abs(root.X_star)
        x_parts = abs((c_p / consts.C_STD_MM).ln()) + abs((c_n / consts.C_STD_MM).ln())
        w_mag_sum = abs(w0) + r * j_abs

        tie = is_stall_tie(consts, jp, jm)
        fwd_small = (not tie) and (jp < jm)
        rev_small = (not tie) and (jm < jp)

        out: dict[str, dict[str, Decimal]] = {
            "theta": {
                "alpha": theta_step,
                "beta_plus": zero,
                "beta_minus": zero,
                "beta_net": zero,
                "beta_const": zero,
            },
            "omega": {
                "alpha": theta_step,
                "beta_plus": zero,
                "beta_minus": zero,
                "beta_net": zero,
                "beta_const": zero,
            },
            "drag_heat": {
                "alpha": n_r
                * gamma
                * theta_step
                * theta_step
                * (two * j_abs + e_bar)
                * consts.PN_NM_TO_PJ,
                "beta_plus": zero,
                "beta_minus": zero,
                "beta_net": zero,
                "beta_const": zero,
            },
            "external_work": {
                "alpha": n_r * abs(tau_x) * theta_step * consts.PN_NM_TO_PJ,
                "beta_plus": zero,
                "beta_minus": zero,
                "beta_net": zero,
                "beta_const": zero,
            },
            "population_work": {
                "alpha": scale_e * (w_abs + r * j_abs + r * e_bar),
                "beta_plus": zero,
                "beta_minus": zero,
                "beta_net": scale_e * w_abs * j_max,
                "beta_const": Decimal(13) * scale_e * j_abs * w_mag_sum,
            },
            "kinetic_heat": {
                "alpha": scale_e * (cap_x_abs + r * j_abs + r * e_bar),
                "beta_plus": zero,
                "beta_minus": zero,
                "beta_net": scale_e * cap_x_abs * j_max,
                "beta_const": scale_e
                * j_abs
                * (Decimal(9) * (x_abs + w_abs) + Decimal(3) * x_parts + Decimal(13) * w_mag_sum),
            },
            "forward": {
                "alpha": nr_over_nf * lam * r * jp * (one + two * lam * r * e_bar),
                "beta_plus": nr_over_nf * jp if fwd_small else zero,
                "beta_minus": zero if fwd_small else nr_over_nf * jm,
                "beta_net": zero if fwd_small else nr_over_nf * jp,
                "beta_const": zero,
            },
            "reverse": {
                "alpha": nr_over_nf * (one - lam) * r * jm * (one + two * (one - lam) * r * e_bar),
                "beta_plus": zero if rev_small else nr_over_nf * jp,
                "beta_minus": nr_over_nf * jm if rev_small else zero,
                "beta_net": zero if rev_small else nr_over_nf * jm,
                "beta_const": zero,
            },
        }
        return out


def eval_rate_error(
    coeffs: dict[str, Decimal],
    e_j: Decimal,
    consts: Constants,
    c_plus: int = CEILING_C_PLUS,
    c_minus: int = CEILING_C_MINUS,
    c_net: int = CEILING_C_NET,
) -> Decimal:
    """Evaluate E_{y,k} = alpha*e_j + (beta+*c+ + beta-*c- + beta_net*c_net + beta_const)*u."""
    with localcontext() as ctx:
        ctx.prec = consts.prec
        return coeffs["alpha"] * e_j + consts.U * (
            coeffs["beta_plus"] * Decimal(c_plus)
            + coeffs["beta_minus"] * Decimal(c_minus)
            + coeffs["beta_net"] * Decimal(c_net)
            + coeffs["beta_const"]
        )


def compute_e_y_held_full(
    consts: Constants,
    seg_bounds: list[dict[str, Any]],
    sname: str,
    t_frac: Fraction,
    h_frac: Fraction,
    s_ref: Decimal,
    a_ref: Decimal,
    turned: bool,
    theta_step: Decimal,
    active_seg_idx: int,
) -> Decimal:
    """Exact R-entry tolerance e_y(t) on Arms 3 and 5 (CRITERIA.md §1)."""
    with localcontext() as ctx:
        ctx.prec = consts.prec
        s_cnt_fr = t_frac / h_frac
        if s_cnt_fr.denominator != 1:
            raise ValueError(f"Output time {t_frac} not on step grid {h_frac}")
        s_cnt = Decimal(s_cnt_fr.numerator)
        if sname == "omega":
            e_bar = seg_bounds[active_seg_idx]["e_bar"] if turned else Decimal(0)
            return theta_step * e_bar + Decimal(K_OMEGA) * consts.U * s_ref + a_ref
        if sname == GAP_SERIES:
            return compute_e_gap_held(consts, seg_bounds, t_frac, h_frac)

        e_int = Decimal(0)
        for sb in seg_bounds:
            ov_lo = max(Fraction(0), sb["from_frac"])
            ov_hi = min(t_frac, sb["to_frac"])
            if ov_hi > ov_lo:
                e_int += d_frac(ov_hi - ov_lo, consts.prec) * sb["e_rates"][sname]

        if sname not in ("forward", "reverse"):
            return e_int + Decimal(K_ACC) * (s_cnt + Decimal(1)) * consts.U * s_ref + a_ref

        # One-way record: determine K_y (6 vs 20) and sign-reversal term S_r, C_max(t)
        all_small = True
        first_sign = 0
        reversed_seen = False
        s_r_steps = 0
        c_cum = Decimal(0)
        c_max = Decimal(0)
        for sb in seg_bounds:
            t0: Fraction = sb["from_frac"]
            t1: Fraction = sb["to_frac"]
            if t0 >= t_frac:
                break
            t_hi = min(t_frac, t1)
            dt_fr = t_hi - t0
            j_net = sb["J_plus"] - sb["J_minus"]
            cur_sign = 1 if j_net > 0 else (-1 if j_net < 0 else 0)
            if cur_sign != 0:
                if first_sign == 0:
                    first_sign = cur_sign
                elif cur_sign != first_sign:
                    reversed_seen = True
            is_small = sb["fwd_small"] if sname == "forward" else sb["rev_small"]
            if not is_small:
                all_small = False
                if reversed_seen:
                    st_fr = dt_fr / h_frac
                    if st_fr.denominator != 1:
                        raise ValueError(f"Segment overlap {dt_fr} not a multiple of step {h_frac}")
                    s_r_steps += st_fr.numerator
            c_cum += j_net * d_frac(dt_fr, consts.prec)
            if abs(c_cum) > c_max:
                c_max = abs(c_cum)

        k_y = K_SMALL if all_small else K_LARGE
        rev_term = (
            Decimal(2) * Decimal(s_r_steps + 1) * consts.U * c_max if s_r_steps > 0 else Decimal(0)
        )
        return e_int + Decimal(k_y) * (s_cnt + Decimal(1)) * consts.U * s_ref + rev_term + a_ref


def compute_e_gap_held(
    consts: Constants,
    segments: list[dict[str, Any]],
    t_frac: Fraction,
    h_frac: Fraction,
    c_plus: int = CEILING_C_PLUS,
    c_minus: int = CEILING_C_MINUS,
    c_net: int = CEILING_C_NET,
) -> Decimal:
    """Compute e_gap(t) for Arms 3 and 5 at t > 0 (CRITERIA.md §1)."""
    with localcontext() as ctx:
        ctx.prec = consts.prec
        h_dec = d_frac(h_frac, consts.prec)
        c_cum = Decimal(0)
        best = Decimal(0)
        for seg in segments:
            t0: Fraction = seg["from_frac"]
            t1: Fraction = seg["to_frac"]
            jp_fmol: Decimal = seg["J_plus"]
            jm_fmol: Decimal = seg["J_minus"]
            j_net_fmol: Decimal = jp_fmol - jm_fmol
            if t0 < t_frac:
                t_hi = min(t_frac, t1)
                dt = d_frac(t_hi - t0, consts.prec)
                c_start = c_cum
                c_end = c_cum + j_net_fmol * dt
                c_max_k = max(abs(c_start), abs(c_end))
                j_sum = jp_fmol + jm_fmol
                if j_sum > 0:
                    term1 = (
                        Decimal(c_plus) * jp_fmol
                        + Decimal(c_minus) * jm_fmol
                        + Decimal(c_net) * max(jp_fmol, jm_fmol)
                    ) / j_sum
                    term2 = Decimal(18)
                    term3 = (Decimal(2) * (c_max_k + h_dec * abs(j_net_fmol))) / (h_dec * j_sum)
                    val = consts.U * (term1 + term2 + term3)
                    if val > best:
                        best = val
            dt_full = d_frac(t1 - t0, consts.prec)
            c_cum += j_net_fmol * dt_full
        return best


def compute_e_b_register(
    consts: Constants,
    n_plus: Decimal,
    n_minus: Decimal,
    drive_a: Decimal,
    load_w: Decimal,
    k0: Decimal,
) -> Decimal:
    """Arm 6 C6.2 sequential running-sum bound e_b(n+, n-) (CRITERIA.md §3.5)."""
    with localcontext() as ctx:
        ctx.prec = consts.prec
        n_tot = n_plus + n_minus
        one = Decimal(1)
        half = Decimal("0.5")
        diff_aw = abs(drive_a - load_w)
        ln_k0 = abs(k0.ln())
        ln_xpool = abs(consts.LN_X_POOL)
        term1 = half * n_tot * (n_tot + one) * consts.U * diff_aw
        term2 = (
            (n_tot + one)
            * consts.U
            * (
                Decimal(10) * (abs(drive_a) + abs(load_w))
                + Decimal(4) * ln_xpool
                + Decimal(4) * ln_k0
                + Decimal(34)
            )
        )
        return term1 + term2


# ---------------------------------------------------------------------------
# Gauss-Legendre quadrature & Implicit Gauss-Legendre RK tableau (prec >= 70)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def gauss_legendre_nodes_weights(
    n: int, prec: int = 80
) -> tuple[tuple[Decimal, ...], tuple[Decimal, ...]]:
    """n-point Gauss-Legendre nodes and weights on [-1, 1] at `prec` digits."""
    work_prec = prec + 14
    consts = make_constants(work_prec)
    with localcontext() as ctx:
        ctx.prec = work_prec
        pi_dec = consts.PI
        tol = Decimal(1).scaleb(-(prec + 4))
        nodes: list[Decimal] = [Decimal(0)] * n
        weights: list[Decimal] = [Decimal(0)] * n
        half_n = (n + 1) // 2
        for i in range(half_n):
            # Initial guess via Chebyshev asymptotic approximation
            ang = float(pi_dec) * (i + 0.75) / (n + 0.5)
            x = Decimal.from_float(math.cos(ang))
            for _ in range(100):
                p0 = Decimal(1)
                p1 = x
                for k in range(2, n + 1):
                    p2 = (Decimal(2 * k - 1) * x * p1 - Decimal(k - 1) * p0) / Decimal(k)
                    p0, p1 = p1, p2
                dp = Decimal(n) * (x * p1 - p0) / (x * x - Decimal(1))
                dx = p1 / dp
                x -= dx
                if abs(dx) <= tol:
                    break
            # Final derivative for weight
            p0 = Decimal(1)
            p1 = x
            for k in range(2, n + 1):
                p2 = (Decimal(2 * k - 1) * x * p1 - Decimal(k - 1) * p0) / Decimal(k)
                p0, p1 = p1, p2
            dp = Decimal(n) * (x * p1 - p0) / (x * x - Decimal(1))
            w = Decimal(2) / ((Decimal(1) - x * x) * dp * dp)
            nodes[i] = -x
            nodes[n - 1 - i] = x
            weights[i] = w
            weights[n - 1 - i] = w

    with localcontext() as ctx:
        ctx.prec = prec
        return tuple(+v for v in nodes), tuple(+v for v in weights)


@lru_cache(maxsize=8)
def gauss_legendre_rk_tableau(
    stages: int = 8, prec: int = 80
) -> tuple[tuple[Decimal, ...], tuple[Decimal, ...], tuple[tuple[Decimal, ...], ...]]:
    """Construct s-stage order-(2s) Gauss-Legendre collocation RK tableau (c, b, A)."""
    work_prec = prec + 16
    nodes_m1_1, weights_m1_1 = gauss_legendre_nodes_weights(stages, work_prec)
    with localcontext() as ctx:
        ctx.prec = work_prec
        half = Decimal("0.5")
        c = [(x + Decimal(1)) * half for x in nodes_m1_1]
        b = [w * half for w in weights_m1_1]
        # Construct exact Lagrange basis polynomial l_j(t) = sum_k poly[k] * t^k
        # and integrate from 0 to c_i: a_{ij} = sum_k poly[k] * c_i^(k+1) / (k+1)
        a_mat: list[list[Decimal]] = [[Decimal(0)] * stages for _ in range(stages)]
        for j in range(stages):
            poly = [Decimal(1)]
            denom = Decimal(1)
            for k in range(stages):
                if k == j:
                    continue
                denom *= c[j] - c[k]
                new_poly = [Decimal(0)] * (len(poly) + 1)
                for deg, coef in enumerate(poly):
                    new_poly[deg] -= coef * c[k]
                    new_poly[deg + 1] += coef
                poly = new_poly
            poly = [coef / denom for coef in poly]
            for i in range(stages):
                ci = c[i]
                ci_pow = ci
                val = Decimal(0)
                for deg, coef in enumerate(poly):
                    val += coef * ci_pow / Decimal(deg + 1)
                    ci_pow *= ci
                a_mat[i][j] = val

        # Self-verify stage order conditions sum_j a_{ij} c_j^(k-1) = c_i^k / k
        tol = Decimal(1).scaleb(-(prec + 2))
        for i in range(stages):
            for k in range(1, stages + 1):
                lhs = sum(a_mat[i][j] * (c[j] ** (k - 1)) for j in range(stages))
                rhs = (c[i] ** k) / Decimal(k)
                if abs(lhs - rhs) > tol:
                    raise RuntimeError(f"GL-RK tableau order condition failed at ({i}, {k})")

    with localcontext() as ctx:
        ctx.prec = prec
        return (
            tuple(+v for v in c),
            tuple(+v for v in b),
            tuple(tuple(+v for v in row) for row in a_mat),
        )


def _solve_linear_system(
    a_in: list[list[Decimal]], b_in: list[Decimal], prec: int
) -> list[Decimal]:
    """Dense Gaussian elimination with partial pivoting in Decimal."""
    n = len(b_in)
    with localcontext() as ctx:
        ctx.prec = prec
        a = [row[:] for row in a_in]
        b = b_in[:]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(a[r][col]))
            if a[piv][col] == 0:
                raise ZeroDivisionError("Singular Jacobian in GL-RK Newton solve")
            if piv != col:
                a[col], a[piv] = a[piv], a[col]
                b[col], b[piv] = b[piv], b[col]
            pv = a[col][col]
            for r in range(col + 1, n):
                fac = a[r][col] / pv
                if fac != 0:
                    for c_idx in range(col + 1, n):
                        a[r][c_idx] -= fac * a[col][c_idx]
                    b[r] -= fac * b[col]
        x = [Decimal(0)] * n
        for r in range(n - 1, -1, -1):
            s = b[r]
            for c_idx in range(r + 1, n):
                s -= a[r][c_idx] * x[c_idx]
            x[r] = s / a[r][r]
        return x


# ---------------------------------------------------------------------------
# Arm 4 physics helper & TWO independent high-order integrators (LAWS.md §6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Arm4Params:
    consts: Constants
    thermal: ThermalParams
    n_p0: Decimal
    n_n0: Decimal
    v_p: Decimal
    v_n: Decimal
    z: Decimal
    c_cap: Decimal
    v0: Decimal
    kap: Decimal
    lam: Decimal
    zeta: Decimal
    steps_per_turn: int
    theta_step: Decimal
    n_r: Decimal
    gamma: Decimal
    r: Decimal
    nr_over_nf: Decimal
    nf_over_nr: Decimal
    segments: tuple[dict[str, Any], ...]
    end_frac: Fraction


def build_merged_segments(world: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    """Merge torque_pN_nm and lock schedules into piecewise-constant segments."""
    end_f = Fraction(world["end_s"])
    torque_sched = [(Fraction(t), d_float(v)) for t, v in world["torque_pN_nm"]]
    lock_sched = [(Fraction(t), int(v)) for t, v in world["lock"]]
    bps = sorted({t for t, _ in torque_sched} | {t for t, _ in lock_sched} | {end_f})
    segs: list[dict[str, Any]] = []

    def _active_tau(t: Fraction) -> Decimal:
        val = torque_sched[0][1]
        for ts, v in torque_sched:
            if ts <= t:
                val = v
            else:
                break
        return val

    def _active_lock(t: Fraction) -> int:
        val = lock_sched[0][1]
        for ts, v in lock_sched:
            if ts <= t:
                val = v
            else:
                break
        return val

    for idx in range(len(bps) - 1):
        t0, t1 = bps[idx], bps[idx + 1]
        segs.append(
            {
                "index": idx,
                "from_frac": t0,
                "to_frac": t1,
                "from_s": float(t0),
                "to_s": float(t1),
                "tau": _active_tau(t0),
                "lock": _active_lock(t0),
            }
        )
    return tuple(segs)


def make_arm4_params(world: dict[str, Any], consts: Constants) -> Arm4Params:
    thermal = make_thermal(consts, world["temperature_K"])
    with localcontext() as ctx:
        ctx.prec = consts.prec
        v_p = d_float(world["ion"]["volumes_pL"]["P"])
        v_n = d_float(world["ion"]["volumes_pL"]["N"])
        c_p0 = d_float(world["ion"]["start_mM"]["P"])
        c_n0 = d_float(world["ion"]["start_mM"]["N"])
        n_p0 = v_p * c_p0
        n_n0 = v_n * c_n0
        z = d_float(world["ion"]["valence"])
        c_cap = d_float(world["membrane"]["capacitance_pF"])
        v0 = d_float(world["membrane"]["start_voltage_mV"])
        pop = world["population"]
        kap = d_float(pop["capacity_fmol_s"])
        lam = d_float(pop["load_share"])
        zeta = d_float(pop["voltage_share"])
        spt = int(pop["steps_per_turn"])
        theta_step = consts.TWO_PI / Decimal(spt)
        n_r = Decimal(int(world["rotor"]["count"]))
        gamma = parse_drag(world["rotor"]["drag"], consts)
        r = theta_step * theta_step * gamma / thermal.kBT_pNnm
        nr_over_nf = n_r / consts.N_F
        nf_over_nr = consts.N_F / n_r
    return Arm4Params(
        consts=consts,
        thermal=thermal,
        n_p0=n_p0,
        n_n0=n_n0,
        v_p=v_p,
        v_n=v_n,
        z=z,
        c_cap=c_cap,
        v0=v0,
        kap=kap,
        lam=lam,
        zeta=zeta,
        steps_per_turn=spt,
        theta_step=theta_step,
        n_r=n_r,
        gamma=gamma,
        r=r,
        nr_over_nf=nr_over_nf,
        nf_over_nr=nf_over_nr,
        segments=build_merged_segments(world),
        end_frac=Fraction(world["end_s"]),
    )


@dataclass(frozen=True)
class Arm4Stage:
    m: Decimal
    n_P: Decimal
    n_N: Decimal
    V_PN: Decimal
    x: Decimal
    w0: Decimal
    root: RootResult
    omega: Decimal
    J_plus: Decimal
    J_minus: Decimal
    J_net: Decimal
    dJ_net_dm: Decimal
    dJ_plus_dm: Decimal
    d_theta: Decimal
    d_drag_heat: Decimal
    d_external_work: Decimal
    d_population_work: Decimal
    d_kinetic_heat: Decimal


def eval_arm4_stage(
    p: Arm4Params,
    m: Decimal,
    tau_x: Decimal,
    locked: int,
    j_hint: Decimal | None = None,
    prec: int | None = None,
) -> Arm4Stage:
    """Evaluate exact instantaneous state, rates, and analytic dJ/dm for Arm 4 at state m."""
    use_prec = prec if prec is not None else p.consts.prec
    consts = p.consts if use_prec == p.consts.prec else make_constants(use_prec)
    thermal = p.thermal if use_prec == p.consts.prec else make_thermal(consts, float(p.thermal.T))
    with localcontext() as ctx:
        ctx.prec = use_prec
        zero = Decimal(0)
        one = Decimal(1)
        n_p = p.n_p0 - m
        n_n = p.n_n0 + m
        if n_p <= 0 or n_n <= 0:
            raise ValueError(f"Arm 4 pool depleted: n_P={n_p}, n_N={n_n}, m={m}")
        c_p = n_p / p.v_p
        c_n = n_n / p.v_n
        v_pn = p.v0 - p.z * consts.F_CONST * m / p.c_cap
        psi = v_pn * thermal.e_mV_over_kBT
        x = (c_n / c_p).ln() - p.z * psi
        w0 = -p.theta_step * tau_x / thermal.kBT_pNnm
        if locked == 1:
            dummy_root = RootResult(
                j_star=zero,
                j_free=zero,
                j_plus=zero,
                j_minus=zero,
                f_prime=one,
                w_star=w0,
                X_star=x + w0,
                residual=zero,
                lo=zero,
                hi=zero,
            )
            return Arm4Stage(
                m=m,
                n_P=n_p,
                n_N=n_n,
                V_PN=v_pn,
                x=x,
                w0=w0,
                root=dummy_root,
                omega=zero,
                J_plus=zero,
                J_minus=zero,
                J_net=zero,
                dJ_net_dm=zero,
                dJ_plus_dm=zero,
                d_theta=zero,
                d_drag_heat=zero,
                d_external_work=zero,
                d_population_work=zero,
                d_kinetic_heat=zero,
            )

        bp = p.kap * (c_p / consts.C_STD_MM) * (p.zeta * p.z * psi).exp() * p.nf_over_nr
        bm = p.kap * (c_n / consts.C_STD_MM) * (-(one - p.zeta) * p.z * psi).exp() * p.nf_over_nr
        root = solve_root_bracketed(bp, bm, p.lam, w0, p.r, x, prec=use_prec, j_hint=j_hint)
        omega = p.theta_step * root.j_star
        jp = root.j_plus * p.nr_over_nf
        jm = root.j_minus * p.nr_over_nf
        j_net = root.j_star * p.nr_over_nf

        # Analytic implicit derivatives dJ_net/dm and dJ_plus/dm
        alpha_psi = (p.z * p.z * consts.F_CONST / p.c_cap) * thermal.e_mV_over_kBT
        dln_bp_dm = -one / n_p - p.zeta * alpha_psi
        dln_bm_dm = one / n_n + (one - p.zeta) * alpha_psi
        dj_dm = (root.j_plus * dln_bp_dm - root.j_minus * dln_bm_dm) / root.f_prime
        dj_net_dm = dj_dm * p.nr_over_nf
        dj_plus_dm = jp * (dln_bp_dm - p.lam * p.r * dj_dm)

        d_drag = p.n_r * p.gamma * omega * omega * consts.PN_NM_TO_PJ
        d_wx = p.n_r * tau_x * omega * consts.PN_NM_TO_PJ
        d_wp = p.n_r * thermal.kBT_pNnm * root.j_star * root.w_star * consts.PN_NM_TO_PJ
        d_qk = -p.n_r * thermal.kBT_pNnm * root.j_star * root.X_star * consts.PN_NM_TO_PJ
        return Arm4Stage(
            m=m,
            n_P=n_p,
            n_N=n_n,
            V_PN=v_pn,
            x=x,
            w0=w0,
            root=root,
            omega=omega,
            J_plus=jp,
            J_minus=jm,
            J_net=j_net,
            dJ_net_dm=dj_net_dm,
            dJ_plus_dm=dj_plus_dm,
            d_theta=omega,
            d_drag_heat=d_drag,
            d_external_work=d_wx,
            d_population_work=d_wp,
            d_kinetic_heat=d_qk,
        )


def arm4_free_energy(p: Arm4Params, m: Decimal) -> Decimal:
    """Exact total free energy F(m) = F_pools + F_cap in pJ (LAWS.md §6)."""
    with localcontext() as ctx:
        ctx.prec = p.consts.prec
        n_p = p.n_p0 - m
        n_n = p.n_n0 + m
        c_p = n_p / p.v_p
        c_n = n_n / p.v_n
        f_pools = p.thermal.RT_pJ_fmol * (
            n_p * ((c_p / p.consts.C_STD_MM).ln() - Decimal(1))
            + n_n * ((c_n / p.consts.C_STD_MM).ln() - Decimal(1))
        )
        v_pn = p.v0 - p.z * p.consts.F_CONST * m / p.c_cap
        f_cap = Decimal("0.5") * p.c_cap * v_pn * v_pn * Decimal("1e-6")
        return f_pools + f_cap


def _arm4_segment_for_interval(p: Arm4Params, t0: Fraction, t1: Fraction) -> dict[str, Any]:
    for seg in p.segments:
        if seg["from_frac"] <= t0 and t1 <= seg["to_frac"]:
            return seg
    raise ValueError(f"Interval [{t0}, {t1}] crosses a control boundary")


def _arm4_segment_at_time(p: Arm4Params, t: Fraction) -> dict[str, Any]:
    for idx, seg in enumerate(p.segments):
        if idx == len(p.segments) - 1:
            if seg["from_frac"] <= t <= seg["to_frac"]:
                return seg
        else:
            if seg["from_frac"] <= t < seg["to_frac"]:
                return seg
    raise ValueError(f"Time {t} outside [0, {p.end_frac}]")


ACCUM_ARM4_KEYS = (
    "theta",
    "drag_heat",
    "external_work",
    "population_work",
    "kinetic_heat",
    "forward",
    "reverse",
)


def _stage_accum_rates(st: Arm4Stage) -> dict[str, Decimal]:
    return {
        "theta": st.d_theta,
        "drag_heat": st.d_drag_heat,
        "external_work": st.d_external_work,
        "population_work": st.d_population_work,
        "kinetic_heat": st.d_kinetic_heat,
        "forward": st.J_plus,
        "reverse": st.J_minus,
    }


def _arm4_m_quadrature_time(
    p: Arm4Params,
    m_a: Decimal,
    m_b: Decimal,
    tau_x: Decimal,
    nodes: tuple[Decimal, ...],
    weights: tuple[Decimal, ...],
    prec: int,
    j_hint: Decimal | None = None,
) -> tuple[Decimal, Decimal | None]:
    """Evaluate integral_{m_a}^{m_b} dm' / g(m') by Gauss-Legendre quadrature."""
    with localcontext() as ctx:
        ctx.prec = prec
        half = Decimal("0.5")
        mid = (m_a + m_b) * half
        rad = (m_b - m_a) * half
        if rad == 0:
            return Decimal(0), j_hint
        total = Decimal(0)
        hint = j_hint
        for xk, wk in zip(nodes, weights, strict=True):
            mk = mid + rad * xk
            st = eval_arm4_stage(p, mk, tau_x, 0, j_hint=hint, prec=prec)
            hint = st.root.j_star
            total += wk / st.J_net
        return rad * total, hint


def _arm4_m_quadrature_accum(
    p: Arm4Params,
    m_a: Decimal,
    m_b: Decimal,
    tau_x: Decimal,
    nodes: tuple[Decimal, ...],
    weights: tuple[Decimal, ...],
    prec: int,
    j_hint: Decimal | None = None,
) -> tuple[dict[str, Decimal], dict[str, Decimal], Decimal | None]:
    """Evaluate integral_{m_a}^{m_b} (y_dot / g) dm' and total variation integral |y_dot/g||dm'|."""
    with localcontext() as ctx:
        ctx.prec = prec
        half = Decimal("0.5")
        mid = (m_a + m_b) * half
        rad = (m_b - m_a) * half
        dy = {k: Decimal(0) for k in ACCUM_ARM4_KEYS}
        dtv = {k: Decimal(0) for k in ACCUM_ARM4_KEYS}
        if rad == 0:
            return dy, dtv, j_hint
        abs_rad = abs(rad)
        hint = j_hint
        for xk, wk in zip(nodes, weights, strict=True):
            mk = mid + rad * xk
            st = eval_arm4_stage(p, mk, tau_x, 0, j_hint=hint, prec=prec)
            hint = st.root.j_star
            inv_g = Decimal(1) / st.J_net
            rates = _stage_accum_rates(st)
            for k in ACCUM_ARM4_KEYS:
                integrand = rates[k] * inv_g
                dy[k] += wk * integrand
                dtv[k] += wk * abs(integrand)
        for k in ACCUM_ARM4_KEYS:
            dy[k] *= rad
            dtv[k] *= abs_rad
        return dy, dtv, hint


def _find_w_zero_in_m(
    p: Arm4Params, m_a: Decimal, m_b: Decimal, tau_x: Decimal, prec: int
) -> Decimal | None:
    """If w*(m) changes sign strictly between m_a and m_b, locate its root m0 to prec-8 digits."""
    st_a = eval_arm4_stage(p, m_a, tau_x, 0, prec=prec)
    st_b = eval_arm4_stage(p, m_b, tau_x, 0, prec=prec)
    wa, wb = st_a.root.w_star, st_b.root.w_star
    if wa == 0 or wb == 0 or (wa > 0 and wb > 0) or (wa < 0 and wb < 0):
        return None
    with localcontext() as ctx:
        ctx.prec = prec
        lo, hi = m_a, m_b
        wlo = wa
        tol = Decimal(1).scaleb(-(prec - 8))
        for _ in range(300):
            mid = (lo + hi) / Decimal(2)
            wm = eval_arm4_stage(p, mid, tau_x, 0, prec=prec).root.w_star
            if abs(wm) <= tol or abs(hi - lo) <= tol * max(abs(mid), Decimal("1e-20")):
                return mid
            if (wm > 0) == (wlo > 0):
                lo = mid
                wlo = wm
            else:
                hi = mid
        return (lo + hi) / Decimal(2)


def _arm4_m_quadrature_joint(
    p: Arm4Params,
    m_a: Decimal,
    m_b: Decimal,
    tau_x: Decimal,
    nodes: tuple[Decimal, ...],
    weights: tuple[Decimal, ...],
    prec: int,
    j_hint: Decimal | None = None,
) -> tuple[Decimal, dict[str, Decimal], dict[str, Decimal], Decimal | None]:
    """Single-pass Gauss-Legendre quadrature for BOTH time integral and all readout integrals."""
    with localcontext() as ctx:
        ctx.prec = prec
        half = Decimal("0.5")
        mid = (m_a + m_b) * half
        rad = (m_b - m_a) * half
        dy = {k: Decimal(0) for k in ACCUM_ARM4_KEYS}
        dtv = {k: Decimal(0) for k in ACCUM_ARM4_KEYS}
        if rad == 0:
            return Decimal(0), dy, dtv, j_hint
        abs_rad = abs(rad)
        t_tot = Decimal(0)
        hint = j_hint
        for xk, wk in zip(nodes, weights, strict=True):
            mk = mid + rad * xk
            st = eval_arm4_stage(p, mk, tau_x, 0, j_hint=hint, prec=prec)
            hint = st.root.j_star
            inv_g = Decimal(1) / st.J_net
            t_tot += wk * inv_g
            rates = _stage_accum_rates(st)
            for k in ACCUM_ARM4_KEYS:
                integrand = rates[k] * inv_g
                dy[k] += wk * integrand
                dtv[k] += wk * abs(integrand)
        t_tot *= rad
        for k in ACCUM_ARM4_KEYS:
            dy[k] *= rad
            dtv[k] *= abs_rad
        return t_tot, dy, dtv, hint


def integrate_arm4_method_a(
    world: dict[str, Any],
    consts: Constants,
    extra_times: list[Fraction] | None = None,
    gl_order: int = 16,
) -> dict[str, Any]:
    """Method A (LAWS.md §6): exact separable m-quadrature + Newton inversion."""
    work_prec = consts.prec + 6
    consts_hi = make_constants(work_prec)
    p = make_arm4_params(world, consts_hi)
    nodes_hi, weights_hi = gauss_legendre_nodes_weights(gl_order, work_prec)
    nodes_corr, weights_corr = gauss_legendre_nodes_weights(6, work_prec)

    out_fracs = [Fraction(t) for t in world["outputs_s"]]
    seg_bps = [seg["from_frac"] for seg in p.segments] + [p.end_frac]
    grid_set = set(out_fracs) | set(seg_bps)
    if extra_times:
        grid_set |= set(extra_times)
    grid = sorted(grid_set)

    m_cur = Decimal(0)
    accum = {k: Decimal(0) for k in ACCUM_ARM4_KEYS}
    tv = {k: Decimal(0) for k in ACCUM_ARM4_KEYS}
    s_m = Decimal(0)
    max_n_p = p.n_p0
    max_n_n = p.n_n0

    records: dict[Fraction, dict[str, Any]] = {}
    seg0 = _arm4_segment_at_time(p, Fraction(0))
    st0 = eval_arm4_stage(p, m_cur, seg0["tau"], seg0["lock"], prec=work_prec)

    def _snapshot(st_now: Arm4Stage) -> dict[str, Any]:
        with localcontext() as ctx:
            ctx.prec = consts.prec
            vals = {
                "m": +m_cur,
                "theta": +accum["theta"],
                "omega": +st_now.omega,
                "drag_heat": +accum["drag_heat"],
                "external_work": +accum["external_work"],
                "population_work": +accum["population_work"],
                "kinetic_heat": +accum["kinetic_heat"],
                "forward": +accum["forward"],
                "reverse": +accum["reverse"],
                "n_P": +st_now.n_P,
                "n_N": +st_now.n_N,
                "V_PN": +st_now.V_PN,
            }
            s_v = abs(p.z) * consts.F_CONST * (+s_m) / (+p.c_cap)
            scales = {
                "theta": +tv["theta"],
                "omega": abs(+st_now.omega),
                "drag_heat": +tv["drag_heat"],
                "external_work": +tv["external_work"],
                "population_work": +tv["population_work"],
                "kinetic_heat": +tv["kinetic_heat"],
                "forward": +tv["forward"],
                "reverse": +tv["reverse"],
                "n_P": max(+max_n_p, +s_m),
                "n_N": max(+max_n_n, +s_m),
                "V_PN": max(abs(+p.v0), +s_v),
                "m_tv": +s_m,
            }
            return {"values": vals, "scales": scales, "stage": st_now}

    records[Fraction(0)] = _snapshot(st0)

    tol_t = Decimal(1).scaleb(-(consts.prec - 12))
    hint: Decimal | None = st0.root.j_star

    for idx in range(len(grid) - 1):
        t0, t1 = grid[idx], grid[idx + 1]
        seg = _arm4_segment_for_interval(p, t0, t1)
        tau_x = seg["tau"]
        locked = seg["lock"]
        dt_dec = d_frac(t1 - t0, work_prec)

        if locked == 0:
            with localcontext() as ctx:
                ctx.prec = work_prec
                # 4th-order RK seed for m(t1) (~10+ digits accurate)
                s1 = eval_arm4_stage(p, m_cur, tau_x, 0, j_hint=hint, prec=work_prec)
                k1 = s1.J_net
                hint = s1.root.j_star
                s2 = eval_arm4_stage(
                    p, m_cur + Decimal("0.5") * dt_dec * k1, tau_x, 0, j_hint=hint, prec=work_prec
                )
                k2 = s2.J_net
                s3 = eval_arm4_stage(
                    p, m_cur + Decimal("0.5") * dt_dec * k2, tau_x, 0, j_hint=hint, prec=work_prec
                )
                k3 = s3.J_net
                s4 = eval_arm4_stage(p, m_cur + dt_dec * k3, tau_x, 0, j_hint=hint, prec=work_prec)
                k4 = s4.J_net
                m_guess = m_cur + (dt_dec / Decimal(6)) * (
                    k1 + Decimal(2) * k2 + Decimal(2) * k3 + k4
                )

                # Check if w* crosses zero in [m_cur, m_guess]; if not, single joint pass!
                m_zero = _find_w_zero_in_m(p, m_cur, m_guess, tau_x, work_prec)
                if m_zero is None:
                    t_int, dy_tot, dtv_tot, hint = _arm4_m_quadrature_joint(
                        p, m_cur, m_guess, tau_x, nodes_hi, weights_hi, work_prec, j_hint=hint
                    )
                else:
                    t_a, dy_a, dtv_a, hint = _arm4_m_quadrature_joint(
                        p, m_cur, m_zero, tau_x, nodes_hi, weights_hi, work_prec, j_hint=hint
                    )
                    t_b, dy_b, dtv_b, hint = _arm4_m_quadrature_joint(
                        p, m_zero, m_guess, tau_x, nodes_hi, weights_hi, work_prec, j_hint=hint
                    )
                    t_int = t_a + t_b
                    dy_tot = {k: dy_a[k] + dy_b[k] for k in ACCUM_ARM4_KEYS}
                    dtv_tot = {k: dtv_a[k] + dtv_b[k] for k in ACCUM_ARM4_KEYS}

                # Incremental Newton corrections on tiny [m_guess, m_next] (exact to 70+ digits!)
                for _ in range(15):
                    err_t = t_int - dt_dec
                    if abs(err_t) <= tol_t * max(dt_dec, Decimal(1)):
                        break
                    st_g = eval_arm4_stage(p, m_guess, tau_x, 0, j_hint=hint, prec=work_prec)
                    hint = st_g.root.j_star
                    dm = -st_g.J_net * err_t
                    m_next = m_guess + dm
                    dt_corr, dy_corr, dtv_corr, hint = _arm4_m_quadrature_joint(
                        p, m_guess, m_next, tau_x, nodes_corr, weights_corr, work_prec, j_hint=hint
                    )
                    m_guess = m_next
                    t_int += dt_corr
                    sgn = (
                        Decimal(1)
                        if (m_next - m_cur) * (m_next - (m_next - dm)) >= 0
                        else Decimal(-1)
                    )
                    for k in ACCUM_ARM4_KEYS:
                        dy_tot[k] += dy_corr[k]
                        dtv_tot[k] += sgn * dtv_corr[k]

                for k in ACCUM_ARM4_KEYS:
                    accum[k] += dy_tot[k]
                    tv[k] += dtv_tot[k]
                s_m += abs(m_guess - m_cur)
                m_cur = m_guess
                n_p_now = p.n_p0 - m_cur
                n_n_now = p.n_n0 + m_cur
                if abs(n_p_now) > max_n_p:
                    max_n_p = abs(n_p_now)
                if abs(n_n_now) > max_n_n:
                    max_n_n = abs(n_n_now)

        # Evaluate row state using controls active AT t1
        seg_t1 = _arm4_segment_at_time(p, t1)
        st_t1 = eval_arm4_stage(
            p, m_cur, seg_t1["tau"], seg_t1["lock"], j_hint=hint, prec=work_prec
        )
        if seg_t1["lock"] == 0:
            hint = st_t1.root.j_star
        records[t1] = _snapshot(st_t1)

    return {
        "params": make_arm4_params(world, consts),
        "grid": grid,
        "outputs": out_fracs,
        "records": records,
    }


def integrate_arm4_method_b(
    world: dict[str, Any],
    consts: Constants,
    stages: int = 8,
    substeps_per_output: int = 1,
) -> dict[str, Any]:
    """Method B (LAWS.md §6): independent s-stage order-(2s) implicit Gauss-Legendre RK in t."""
    work_prec = consts.prec + 6
    consts_hi = make_constants(work_prec)
    p = make_arm4_params(world, consts_hi)
    c_tab, b_tab, a_tab = gauss_legendre_rk_tableau(stages, work_prec)

    out_fracs = [Fraction(t) for t in world["outputs_s"]]
    seg_bps = [seg["from_frac"] for seg in p.segments] + [p.end_frac]
    grid = sorted(set(out_fracs) | set(seg_bps))

    m_cur = Decimal(0)
    accum = {k: Decimal(0) for k in ACCUM_ARM4_KEYS}
    records: dict[Fraction, dict[str, Decimal]] = {}

    seg0 = _arm4_segment_at_time(p, Fraction(0))
    st0 = eval_arm4_stage(p, m_cur, seg0["tau"], seg0["lock"], prec=work_prec)
    with localcontext() as ctx:
        ctx.prec = consts.prec
        records[Fraction(0)] = {
            "m": +m_cur,
            "theta": Decimal(0),
            "omega": +st0.omega,
            "drag_heat": Decimal(0),
            "external_work": Decimal(0),
            "population_work": Decimal(0),
            "kinetic_heat": Decimal(0),
            "forward": Decimal(0),
            "reverse": Decimal(0),
            "n_P": +st0.n_P,
            "n_N": +st0.n_N,
            "V_PN": +st0.V_PN,
        }

    tol_rk = Decimal(1).scaleb(-(consts.prec - 10))
    hint: Decimal | None = st0.root.j_star

    for idx in range(len(grid) - 1):
        t0, t1 = grid[idx], grid[idx + 1]
        seg = _arm4_segment_for_interval(p, t0, t1)
        tau_x = seg["tau"]
        locked = seg["lock"]
        if locked == 0:
            with localcontext() as ctx:
                ctx.prec = work_prec
                h_sub = d_frac((t1 - t0) / substeps_per_output, work_prec)
                half = Decimal("0.5")
                for _ in range(substeps_per_output):
                    st_start = eval_arm4_stage(p, m_cur, tau_x, 0, j_hint=hint, prec=work_prec)
                    hint = st_start.root.j_star
                    g0 = st_start.J_net
                    dg0 = st_start.dJ_net_dm
                    # 2nd-order Taylor seed for fast 3-iteration Newton convergence
                    m_stages = [
                        m_cur + (h_sub * c_tab[i]) * g0 + half * (h_sub * c_tab[i]) ** 2 * g0 * dg0
                        for i in range(stages)
                    ]

                    stage_objs: list[Arm4Stage] = []
                    for _it in range(20):
                        stage_objs = []
                        g_vals: list[Decimal] = []
                        dg_dm: list[Decimal] = []
                        for i in range(stages):
                            si = eval_arm4_stage(
                                p, m_stages[i], tau_x, 0, j_hint=hint, prec=work_prec
                            )
                            hint = si.root.j_star
                            stage_objs.append(si)
                            g_vals.append(si.J_net)
                            dg_dm.append(si.dJ_net_dm)
                        res = [
                            m_stages[i]
                            - m_cur
                            - h_sub * sum(a_tab[i][j] * g_vals[j] for j in range(stages))
                            for i in range(stages)
                        ]
                        max_res = max(abs(v) for v in res)
                        if max_res <= tol_rk * max(abs(m_cur), abs(h_sub * g0), Decimal("1e-30")):
                            break
                        jac = [
                            [
                                (Decimal(1) if i == j else Decimal(0))
                                - h_sub * a_tab[i][j] * dg_dm[j]
                                for j in range(stages)
                            ]
                            for i in range(stages)
                        ]
                        delta = _solve_linear_system(jac, [-v for v in res], work_prec)
                        for i in range(stages):
                            m_stages[i] += delta[i]

                    m_cur += h_sub * sum(b_tab[i] * stage_objs[i].J_net for i in range(stages))
                    for k in ACCUM_ARM4_KEYS:
                        accum[k] += h_sub * sum(
                            b_tab[i] * _stage_accum_rates(stage_objs[i])[k] for i in range(stages)
                        )

        seg_t1 = _arm4_segment_at_time(p, t1)
        st_t1 = eval_arm4_stage(
            p, m_cur, seg_t1["tau"], seg_t1["lock"], j_hint=hint, prec=work_prec
        )
        if seg_t1["lock"] == 0:
            hint = st_t1.root.j_star
        with localcontext() as ctx:
            ctx.prec = consts.prec
            records[t1] = {
                "m": +m_cur,
                "theta": +accum["theta"],
                "omega": +st_t1.omega,
                "drag_heat": +accum["drag_heat"],
                "external_work": +accum["external_work"],
                "population_work": +accum["population_work"],
                "kinetic_heat": +accum["kinetic_heat"],
                "forward": +accum["forward"],
                "reverse": +accum["reverse"],
                "n_P": +st_t1.n_P,
                "n_N": +st_t1.n_N,
                "V_PN": +st_t1.V_PN,
            }

    return {"grid": grid, "outputs": out_fracs, "records": records}


def integrate_arm4_ars222(
    world: dict[str, Any],
    consts: Constants,
    h_frac: Fraction,
    p7_mode: bool = False,
) -> dict[str, Any]:
    """Explicit ARS(2,2,2) step-error model (LAWS.md §10) in high-precision Decimal.

    When `p7_mode=True`, integrates P7's ODE dm/dt = J+ and tracks R_7m, R_7e.
    """
    p = make_arm4_params(world, consts)
    n_steps_fr = p.end_frac / h_frac
    if n_steps_fr.denominator != 1:
        raise ValueError(f"Step {h_frac} does not divide end_s {p.end_frac}")
    n_steps = n_steps_fr.numerator

    gamma_a = consts.GAMMA_ARS
    delta = consts.DELTA_ARS
    with localcontext() as ctx:
        ctx.prec = consts.prec
        one_m_delta = Decimal(1) - delta
    h_dec = d_frac(h_frac, consts.prec)
    out_set = {Fraction(t) for t in world["outputs_s"]}

    m_cur = Decimal(0)
    accum = {k: Decimal(0) for k in ACCUM_ARM4_KEYS}
    r7m = Decimal(0)
    r7e = Decimal(0)

    records: dict[Fraction, dict[str, Decimal]] = {}
    step_residuals: list[dict[str, Any]] = []

    seg0 = _arm4_segment_at_time(p, Fraction(0))
    st0 = eval_arm4_stage(p, m_cur, seg0["tau"], seg0["lock"])
    hint: Decimal | None = st0.root.j_star

    def _row(st_now: Arm4Stage) -> dict[str, Decimal]:
        return {
            "m": m_cur,
            "theta": accum["theta"],
            "omega": st_now.omega,
            "drag_heat": accum["drag_heat"],
            "external_work": accum["external_work"],
            "population_work": accum["population_work"],
            "kinetic_heat": accum["kinetic_heat"],
            "forward": accum["forward"],
            "reverse": accum["reverse"],
            "n_P": st_now.n_P,
            "n_N": st_now.n_N,
            "V_PN": st_now.V_PN,
            "R7m": r7m,
            "R7e": r7e,
        }

    if Fraction(0) in out_set:
        records[Fraction(0)] = _row(st0)

    with localcontext() as ctx:
        ctx.prec = consts.prec
        for step_idx in range(n_steps):
            t_n = step_idx * h_frac
            t_next = (step_idx + 1) * h_frac
            seg = _arm4_segment_for_interval(p, t_n, t_next)
            tau_x = seg["tau"]
            locked = seg["lock"]
            if locked == 0:
                s1 = eval_arm4_stage(p, m_cur, tau_x, 0, j_hint=hint)
                hint = s1.root.j_star
                g1 = s1.J_plus if p7_mode else s1.J_net
                m2 = m_cur + gamma_a * h_dec * g1
                s2 = eval_arm4_stage(p, m2, tau_x, 0, j_hint=hint)
                hint = s2.root.j_star
                g2 = s2.J_plus if p7_mode else s2.J_net
                m_cur += h_dec * (delta * g1 + one_m_delta * g2)
                r1 = _stage_accum_rates(s1)
                r2 = _stage_accum_rates(s2)
                for k in ACCUM_ARM4_KEYS:
                    accum[k] += h_dec * (delta * r1[k] + one_m_delta * r2[k])
                if p7_mode:
                    r7m += h_dec * (delta * s1.J_minus + one_m_delta * s2.J_minus)
                    dr7e_1 = p.thermal.RT_pJ_fmol * s1.x * s1.J_minus
                    dr7e_2 = p.thermal.RT_pJ_fmol * s2.x * s2.J_minus
                    r7e += h_dec * (delta * dr7e_1 + one_m_delta * dr7e_2)
            if p7_mode:
                step_residuals.append(
                    {"t_frac": t_next, "t_s": float(t_next), "R7m": r7m, "R7e": r7e}
                )
            if t_next in out_set:
                seg_next = _arm4_segment_at_time(p, t_next)
                st_next = eval_arm4_stage(p, m_cur, seg_next["tau"], seg_next["lock"], j_hint=hint)
                if seg_next["lock"] == 0:
                    hint = st_next.root.j_star
                records[t_next] = _row(st_next)

    return {"records": records, "step_residuals": step_residuals}


def integrate_arm4_euler(
    world: dict[str, Any],
    consts: Constants,
    h_frac: Fraction,
) -> dict[Fraction, dict[str, Decimal]]:
    """Explicit Euler y+ = y + h * g(y) in high-precision Decimal for P14 (LAWS.md §11)."""
    p = make_arm4_params(world, consts)
    n_steps = (p.end_frac / h_frac).numerator
    h_dec = d_frac(h_frac, consts.prec)
    out_set = {Fraction(t) for t in world["outputs_s"]}

    m_cur = Decimal(0)
    accum = {k: Decimal(0) for k in ACCUM_ARM4_KEYS}
    records: dict[Fraction, dict[str, Decimal]] = {}

    seg0 = _arm4_segment_at_time(p, Fraction(0))
    st0 = eval_arm4_stage(p, m_cur, seg0["tau"], seg0["lock"])
    hint: Decimal | None = st0.root.j_star

    def _row(st_now: Arm4Stage) -> dict[str, Decimal]:
        return {
            "theta": accum["theta"],
            "omega": st_now.omega,
            "drag_heat": accum["drag_heat"],
            "external_work": accum["external_work"],
            "population_work": accum["population_work"],
            "kinetic_heat": accum["kinetic_heat"],
            "forward": accum["forward"],
            "reverse": accum["reverse"],
            "n_P": st_now.n_P,
            "n_N": st_now.n_N,
            "V_PN": st_now.V_PN,
        }

    if Fraction(0) in out_set:
        records[Fraction(0)] = _row(st0)

    with localcontext() as ctx:
        ctx.prec = consts.prec
        for step_idx in range(n_steps):
            t_n = step_idx * h_frac
            t_next = (step_idx + 1) * h_frac
            seg = _arm4_segment_for_interval(p, t_n, t_next)
            if seg["lock"] == 0:
                s1 = eval_arm4_stage(p, m_cur, seg["tau"], 0, j_hint=hint)
                hint = s1.root.j_star
                m_cur += h_dec * s1.J_net
                rates = _stage_accum_rates(s1)
                for k in ACCUM_ARM4_KEYS:
                    accum[k] += h_dec * rates[k]
            if t_next in out_set:
                seg_next = _arm4_segment_at_time(p, t_next)
                st_next = eval_arm4_stage(p, m_cur, seg_next["tau"], seg_next["lock"], j_hint=hint)
                if seg_next["lock"] == 0:
                    hint = st_next.root.j_star
                records[t_next] = _row(st_next)
    return records


def integrate_arm4_p7_exact(
    world: dict[str, Any],
    consts: Constants,
    h_frac: Fraction,
    stages: int = 6,
) -> dict[str, Any]:
    """High-order implicit GL-RK for P7 (dm/dt = J+ while unlocked) at every step time."""
    work_prec = consts.prec + 6
    consts_hi = make_constants(work_prec)
    p = make_arm4_params(world, consts_hi)
    c_tab, b_tab, a_tab = gauss_legendre_rk_tableau(stages, work_prec)

    n_steps = (p.end_frac / h_frac).numerator
    h_dec = d_frac(h_frac, work_prec)
    out_set = {Fraction(t) for t in world["outputs_s"]}

    m_cur = Decimal(0)
    theta_cur = Decimal(0)
    r7m = Decimal(0)
    r7e = Decimal(0)
    s_r7e = Decimal(0)

    seg0 = _arm4_segment_at_time(p, Fraction(0))
    st0 = eval_arm4_stage(p, m_cur, seg0["tau"], seg0["lock"], prec=work_prec)
    hint: Decimal | None = st0.root.j_star

    records: dict[Fraction, dict[str, Decimal]] = {}
    if Fraction(0) in out_set:
        with localcontext() as ctx:
            ctx.prec = consts.prec
            records[Fraction(0)] = {
                "m": Decimal(0),
                "theta": Decimal(0),
                "n_P": +st0.n_P,
                "n_N": +st0.n_N,
                "V_PN": +st0.V_PN,
                "R7m": Decimal(0),
                "R7e": Decimal(0),
            }

    step_residuals: list[dict[str, Any]] = []
    tol_rk = Decimal(1).scaleb(-(consts.prec - 12))

    for step_idx in range(n_steps):
        t_n = step_idx * h_frac
        t_next = (step_idx + 1) * h_frac
        seg = _arm4_segment_for_interval(p, t_n, t_next)
        tau_x = seg["tau"]
        if seg["lock"] == 0:
            with localcontext() as ctx:
                ctx.prec = work_prec
                st_start = eval_arm4_stage(p, m_cur, tau_x, 0, j_hint=hint, prec=work_prec)
                hint = st_start.root.j_star
                g0 = st_start.J_plus
                dg0 = st_start.dJ_plus_dm
                half = Decimal("0.5")
                m_stages = [
                    m_cur + (h_dec * c_tab[i]) * g0 + half * (h_dec * c_tab[i]) ** 2 * g0 * dg0
                    for i in range(stages)
                ]
                stage_objs: list[Arm4Stage] = []
                for _ in range(20):
                    stage_objs = []
                    g_vals: list[Decimal] = []
                    dg_dm: list[Decimal] = []
                    for i in range(stages):
                        si = eval_arm4_stage(p, m_stages[i], tau_x, 0, j_hint=hint, prec=work_prec)
                        hint = si.root.j_star
                        stage_objs.append(si)
                        g_vals.append(si.J_plus)
                        dg_dm.append(si.dJ_plus_dm)
                    res = [
                        m_stages[i]
                        - m_cur
                        - h_dec * sum(a_tab[i][j] * g_vals[j] for j in range(stages))
                        for i in range(stages)
                    ]
                    if max(abs(v) for v in res) <= tol_rk * max(
                        abs(m_cur), abs(h_dec * g0), Decimal("1e-30")
                    ):
                        break
                    jac = [
                        [
                            (Decimal(1) if i == j else Decimal(0)) - h_dec * a_tab[i][j] * dg_dm[j]
                            for j in range(stages)
                        ]
                        for i in range(stages)
                    ]
                    delta_m = _solve_linear_system(jac, [-v for v in res], work_prec)
                    for i in range(stages):
                        m_stages[i] += delta_m[i]
                m_cur += h_dec * sum(b_tab[i] * stage_objs[i].J_plus for i in range(stages))
                theta_cur += h_dec * sum(b_tab[i] * stage_objs[i].d_theta for i in range(stages))
                r7m += h_dec * sum(b_tab[i] * stage_objs[i].J_minus for i in range(stages))
                r7e += h_dec * sum(
                    b_tab[i] * p.thermal.RT_pJ_fmol * stage_objs[i].x * stage_objs[i].J_minus
                    for i in range(stages)
                )
                s_r7e += h_dec * sum(
                    b_tab[i] * abs(p.thermal.RT_pJ_fmol * stage_objs[i].x * stage_objs[i].J_minus)
                    for i in range(stages)
                )

        with localcontext() as ctx:
            ctx.prec = consts.prec
            step_residuals.append(
                {
                    "t_frac": t_next,
                    "t_s": float(t_next),
                    "R7m": +r7m,
                    "s_R7m": +r7m,
                    "R7e": +r7e,
                    "s_R7e": +s_r7e,
                }
            )
            if t_next in out_set:
                seg_next = _arm4_segment_at_time(p, t_next)
                st_next = eval_arm4_stage(
                    p, m_cur, seg_next["tau"], seg_next["lock"], j_hint=hint, prec=work_prec
                )
                records[t_next] = {
                    "m": +m_cur,
                    "theta": +theta_cur,
                    "n_P": +st_next.n_P,
                    "n_N": +st_next.n_N,
                    "V_PN": +st_next.V_PN,
                    "R7m": +r7m,
                    "R7e": +r7e,
                }

    return {"records": records, "step_residuals": step_residuals}


def find_arm4_extrema(
    world: dict[str, Any],
    consts: Constants,
    traj_a: dict[str, Any],
) -> dict[str, Any]:
    """Find exact continuous maxima of root terms across unlocked Arm 4 segments (SPEC.md §6)."""
    p = make_arm4_params(world, consts)
    recs = traj_a["records"]

    def _metrics(m_val: Decimal, tau_x: Decimal) -> dict[str, Decimal]:
        st = eval_arm4_stage(p, m_val, tau_x, 0)
        with localcontext() as ctx:
            ctx.prec = consts.prec
            return {
                "j_free_fprime": abs(st.root.j_free) * st.root.f_prime,
                "j_star": abs(st.root.j_star),
                "j_plus": st.root.j_plus,
                "j_minus": st.root.j_minus,
                "w": abs(st.root.w_star),
            }

    # Start (t = 0, segment 0)
    start_metrics = _metrics(Decimal(0), p.segments[0]["tau"])
    start_block = {k: start_metrics[k] for k in ("j_free_fprime", "j_star", "j_plus", "j_minus")}

    keys = ("j_free_fprime", "j_star", "j_plus", "j_minus", "w")
    best_val: dict[str, Decimal] = {k: Decimal(-1) for k in keys}
    best_state: dict[str, dict[str, Any]] = {}

    with localcontext() as ctx:
        ctx.prec = consts.prec
        phi = (Decimal(5).sqrt() - Decimal(1)) / Decimal(2)
        tol_m = Decimal(1).scaleb(-(consts.prec - 20))

        for seg in p.segments:
            if seg["lock"] == 1:
                continue
            tau_x = seg["tau"]
            m_start = recs[seg["from_frac"]]["values"]["m"]
            m_end = recs[seg["to_frac"]]["values"]["m"]
            m_lo, m_hi = (m_start, m_end) if m_start <= m_end else (m_end, m_start)
            n_samp = 64
            ms = (
                [m_lo]
                + [m_lo + (m_hi - m_lo) * Decimal(i) / Decimal(n_samp) for i in range(1, n_samp)]
                + [m_hi]
            )
            samples = [_metrics(mv, tau_x) for mv in ms]
            for k in keys:
                vals = [s[k] for s in samples]
                idx_max = max(range(len(vals)), key=lambda i: vals[i])
                cand_m = ms[idx_max]
                cand_v = vals[idx_max]
                # Refine with golden-section search if interior maximum
                if 0 < idx_max < n_samp:
                    a = ms[idx_max - 1]
                    b = ms[idx_max + 1]
                    c_pt = b - phi * (b - a)
                    d_pt = a + phi * (b - a)
                    fc = _metrics(c_pt, tau_x)[k]
                    fd = _metrics(d_pt, tau_x)[k]
                    for _ in range(250):
                        if abs(b - a) <= tol_m * max(abs(a), abs(b), Decimal("1e-20")):
                            break
                        if fc < fd:
                            a = c_pt
                            c_pt = d_pt
                            fc = fd
                            d_pt = a + phi * (b - a)
                            fd = _metrics(d_pt, tau_x)[k]
                        else:
                            b = d_pt
                            d_pt = c_pt
                            fd = fc
                            c_pt = b - phi * (b - a)
                            fc = _metrics(c_pt, tau_x)[k]
                    cand_m = (a + b) / Decimal(2)
                    cand_v = _metrics(cand_m, tau_x)[k]
                if cand_v > best_val[k]:
                    best_val[k] = cand_v
                    best_state[k] = {"m": cand_m, "segment": seg["index"]}

    m_variation = recs[p.end_frac]["scales"]["m_tv"]
    max_block = dict(best_val)
    max_block["m_variation"] = m_variation
    return {"start": start_block, "max": max_block, "max_state": best_state}


def check12_min_heat_ratio(
    world: dict[str, Any],
    consts: Constants,
    steps_frac: list[Fraction],
    traj_a: dict[str, Any] | None = None,
) -> Decimal:
    """SPEC.md §8 Check 12: smallest ratio of drag/kinetic heat rates at t_n + gamma_a*h vs t_n.

    Fast binary64 RK4 scan anchored to exact `traj_a` outputs locates the worst
    (h, t_n) candidates in milliseconds, then exact `consts.prec`-digit Method A
    quadrature evaluates the top candidates and every segment start to full precision.
    """
    p = make_arm4_params(world, consts)
    if traj_a is None:
        traj_a = integrate_arm4_method_a(world, consts, gl_order=12)
    recs_a = traj_a["records"]
    out_fracs: list[Fraction] = traj_a["outputs"]
    h_out = out_fracs[1] - out_fracs[0]

    # Binary64 fast stage evaluator for candidate screening
    v_p_f = float(p.v_p)
    v_n_f = float(p.v_n)
    n_p0_f = float(p.n_p0)
    n_n0_f = float(p.n_n0)
    z_f = float(p.z)
    f_f = float(consts.F_CONST)
    c_cap_f = float(p.c_cap)
    v0_f = float(p.v0)
    kbt_j_f = float(p.thermal.kBT_J)
    kbt_pnnm_f = float(p.thermal.kBT_pNnm)
    e_ch_f = float(consts.E_CHARGE)
    th_f = float(p.theta_step)
    kap_f = float(p.kap)
    lam_f = float(p.lam)
    zeta_f = float(p.zeta)
    n_r_f = float(p.n_r)
    n_f_f = float(consts.N_F)
    gamma_f = float(p.gamma)
    r_f = float(p.r)
    gamma_a_f = 1.0 - 1.0 / math.sqrt(2.0)

    def _f64_rates(m_f: float, tau_f: float) -> tuple[float, float, float]:
        n_p = n_p0_f - m_f
        n_n = n_n0_f + m_f
        c_p = n_p / v_p_f
        c_n = n_n / v_n_f
        v_pn = v0_f - z_f * f_f * m_f / c_cap_f
        psi = e_ch_f * v_pn * 1e-3 / kbt_j_f
        x = math.log(c_n / c_p) - z_f * psi
        w0 = -th_f * tau_f / kbt_pnnm_f
        bp = kap_f * c_p * math.exp(zeta_f * z_f * psi) * n_f_f / n_r_f
        bm = kap_f * c_n * math.exp(-(1.0 - zeta_f) * z_f * psi) * n_f_f / n_r_f
        j = _bisect_root_f64(bp, bm, lam_f, w0, r_f, x)
        w = w0 + r_f * j
        om = th_f * j
        j_net = j * n_r_f / n_f_f
        d_drag = n_r_f * gamma_f * om * om * 1e-9
        d_kin = -n_r_f * kbt_pnnm_f * j * (x + w) * 1e-9
        return j_net, d_drag, d_kin

    def _f64_rk4(m0: float, dt: float, tau_f: float) -> float:
        k1 = _f64_rates(m0, tau_f)[0]
        k2 = _f64_rates(m0 + 0.5 * dt * k1, tau_f)[0]
        k3 = _f64_rates(m0 + 0.5 * dt * k2, tau_f)[0]
        k4 = _f64_rates(m0 + dt * k3, tau_f)[0]
        return m0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # Build fast f64 trajectory on finest grid anchored at exact traj_a outputs
    h_fine = min(steps_frac)
    n_fine = (p.end_frac / h_fine).numerator
    m_f64_grid: dict[Fraction, float] = {}
    m_cur_f = 0.0
    m_f64_grid[Fraction(0)] = 0.0
    for i in range(n_fine):
        t_n = i * h_fine
        t_next = (i + 1) * h_fine
        if t_n in recs_a:
            m_cur_f = float(recs_a[t_n]["values"]["m"])
            m_f64_grid[t_n] = m_cur_f
        seg = _arm4_segment_for_interval(p, t_n, t_next)
        if seg["lock"] == 0:
            m_cur_f = _f64_rk4(m_cur_f, float(h_fine), float(seg["tau"]))
        m_f64_grid[t_next] = m_cur_f

    # Screen ALL (h, t_n) pairs across all steps
    candidates: list[tuple[float, Fraction, Fraction]] = []
    seg_starts: set[tuple[Fraction, Fraction]] = set()
    for h_f in steps_frac:
        n_steps = (p.end_frac / h_f).numerator
        dt_g = gamma_a_f * float(h_f)
        for seg in p.segments:
            if seg["lock"] == 0 and seg["from_frac"] < p.end_frac:
                seg_starts.add((h_f, seg["from_frac"]))
        for i in range(n_steps):
            t_n = i * h_f
            t_next = (i + 1) * h_f
            seg = _arm4_segment_for_interval(p, t_n, t_next)
            if seg["lock"] == 1:
                continue
            tau_f = float(seg["tau"])
            m_n = m_f64_grid[t_n]
            _, d0, q0 = _f64_rates(m_n, tau_f)
            m_mid = _f64_rk4(m_n, dt_g, tau_f)
            _, d1, q1 = _f64_rates(m_mid, tau_f)
            r_min = 1.0
            if d0 > 0.0:
                r_min = min(r_min, d1 / d0)
            if q0 > 0.0:
                r_min = min(r_min, q1 / q0)
            candidates.append((r_min, h_f, t_n))

    candidates.sort(key=lambda item: item[0])
    refine_pairs: list[tuple[Fraction, Fraction]] = list(seg_starts)
    for _, h_f, t_n in candidates[:16]:
        if (h_f, t_n) not in seg_starts:
            refine_pairs.append((h_f, t_n))

    # Exact `consts.prec`-digit refinement via Method A quadrature from exact traj_a anchor
    nodes, weights = gauss_legendre_nodes_weights(16, consts.prec)
    gamma_a = consts.GAMMA_ARS
    min_ratio = Decimal(1)

    def _exact_advance_m(m_start: Decimal, dt_dec: Decimal, tau_x: Decimal) -> Decimal:
        if dt_dec == 0:
            return m_start
        with localcontext() as ctx:
            ctx.prec = consts.prec
            s1 = eval_arm4_stage(p, m_start, tau_x, 0)
            k1 = s1.J_net
            s2 = eval_arm4_stage(
                p, m_start + Decimal("0.5") * dt_dec * k1, tau_x, 0, j_hint=s1.root.j_star
            )
            k2 = s2.J_net
            s3 = eval_arm4_stage(
                p, m_start + Decimal("0.5") * dt_dec * k2, tau_x, 0, j_hint=s2.root.j_star
            )
            k3 = s3.J_net
            s4 = eval_arm4_stage(p, m_start + dt_dec * k3, tau_x, 0, j_hint=s3.root.j_star)
            k4 = s4.J_net
            m_end = m_start + (dt_dec / Decimal(6)) * (k1 + Decimal(2) * k2 + Decimal(2) * k3 + k4)
            tol_t = Decimal(1).scaleb(-(consts.prec - 14))
            for _ in range(12):
                t_int, _ = _arm4_m_quadrature_time(
                    p, m_start, m_end, tau_x, nodes, weights, consts.prec
                )
                err = t_int - dt_dec
                if abs(err) <= tol_t * max(dt_dec, Decimal(1)):
                    break
                st_e = eval_arm4_stage(p, m_end, tau_x, 0)
                m_end -= st_e.J_net * err
            return m_end

    with localcontext() as ctx:
        ctx.prec = consts.prec
        for h_f, t_n in refine_pairs:
            seg = _arm4_segment_for_interval(p, t_n, t_n + h_f)
            if seg["lock"] == 1:
                continue
            tau_x = seg["tau"]
            # Anchor at largest output time <= t_n within same segment
            k_out = int(t_n // h_out)
            t_anchor = max(k_out * h_out, seg["from_frac"])
            m_anchor = recs_a[t_anchor]["values"]["m"]
            m_n_exact = _exact_advance_m(m_anchor, d_frac(t_n - t_anchor, consts.prec), tau_x)
            dt_gamma = gamma_a * d_frac(h_f, consts.prec)
            m_mid_exact = _exact_advance_m(m_n_exact, dt_gamma, tau_x)
            st_n = eval_arm4_stage(p, m_n_exact, tau_x, 0)
            st_mid = eval_arm4_stage(p, m_mid_exact, tau_x, 0, j_hint=st_n.root.j_star)
            if st_n.d_drag_heat > 0:
                r_d = st_mid.d_drag_heat / st_n.d_drag_heat
                if r_d < min_ratio:
                    min_ratio = r_d
            if st_n.d_kinetic_heat > 0:
                r_q = st_mid.d_kinetic_heat / st_n.d_kinetic_heat
                if r_q < min_ratio:
                    min_ratio = r_q
    return min_ratio


# ---------------------------------------------------------------------------
# Binary64 emulation for Check 10 (SPEC.md §8 #10)
# ---------------------------------------------------------------------------


def _bisect_root_f64(bp: float, bm: float, lam: float, w0: float, r: float, x: float) -> float:
    """52-halving bisection root solver in IEEE-754 binary64."""
    j_free = bp * math.exp(-lam * w0) - bm * math.exp((1.0 - lam) * w0)
    if r == 0.0 or j_free == 0.0:
        return j_free
    bound = -(x + w0) / r
    if j_free > 0.0:
        lo, hi = 0.0, min(j_free, bound)
    else:
        lo, hi = max(j_free, bound), 0.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        w = w0 + r * mid
        fj = mid - (bp * math.exp(-lam * w) - bm * math.exp((1.0 - lam) * w))
        if fj < 0.0:
            lo = mid
        elif fj > 0.0:
            hi = mid
        else:
            return mid
    return 0.5 * (lo + hi)


def _close_one_way_f64(f_t: float, b_t: float, net: float) -> tuple[float, float, float]:
    """D453 'larger, clamped' one-way closure in binary64."""
    denom = f_t + b_t
    gap = abs((f_t - b_t) - net) / denom if denom > 0.0 else 0.0
    if net >= 0.0:
        b = b_t
        f = b + net
    else:
        f = f_t
        b = f - net
    if f < 0.0:
        f = 0.0
    if b < 0.0:
        b = 0.0
    return f, b, gap


def emulate_f64_held_world(
    world: dict[str, Any],
    steps_s: list[float],
    ref_world: dict[str, Any],
    ref_case: dict[str, Any],
    consts: Constants,
) -> Decimal:
    """Binary64 emulation for Arms 3 and 5 (Check 10), returning max(|err|/bound)."""
    turned = bool(world["rotor"]["turned"])
    n_r = float(world["rotor"]["count"])
    drag_val = float(world["rotor"]["drag"]["value"])
    gamma = drag_val if world["rotor"]["drag"]["per"] == "rad_per_s" else drag_val / (2.0 * math.pi)
    t_kelvin = float(world["temperature_K"])
    kbt_pnnm = 1.380649e-23 * t_kelvin * 1e21
    n_f = 602214076.0

    segs = build_merged_segments(world)
    out_fracs = [Fraction(t) for t in world["outputs_s"]]
    end_f = Fraction(world["end_s"])

    if turned:
        pop = world["population"]
        spt = int(pop["steps_per_turn"])
        theta_step = (2.0 * math.pi) / float(spt)
        kap = float(pop["capacity_fmol_s"])
        lam = float(pop["load_share"])
        c_p = float(world["ion"]["start_mM"]["P"])
        c_n = float(world["ion"]["start_mM"]["N"])
        x = math.log(c_n / c_p)
        bp = kap * c_p * n_f / n_r
        bm = kap * c_n * n_f / n_r
        r = theta_step * theta_step * gamma / kbt_pnnm
    else:
        theta_step = 0.0
        lam = 0.0
        x = 0.0
        bp = bm = r = 0.0

    max_frac = Decimal(0)

    def _active_seg(t_f: Fraction) -> dict[str, Any]:
        for i, s in enumerate(segs):
            if i == len(segs) - 1:
                if s["from_frac"] <= t_f <= s["to_frac"]:
                    return s
            else:
                if s["from_frac"] <= t_f < s["to_frac"]:
                    return s
        raise ValueError(f"Time {t_f} outside segments")

    # Precompute ceiling segment data for bounds
    seg_bounds: list[dict[str, Any]] = []
    with localcontext() as ctx:
        ctx.prec = consts.prec
        for s_idx, seg in enumerate(segs):
            sc = ref_case["segments"][s_idx]
            if turned:
                e_bar = Decimal(sc["e_bar"])
                e_rates = {
                    sname: eval_rate_error(
                        {ck: Decimal(cv) for ck, cv in sc["rate_error"][sname].items()},
                        e_bar,
                        consts,
                    )
                    for sname in RATE_ERROR_TURNED_KEYS
                }
                jp_fmol = Decimal(sc["j_plus"]) * Decimal(int(world["rotor"]["count"])) / consts.N_F
                jm_fmol = (
                    Decimal(sc["j_minus"]) * Decimal(int(world["rotor"]["count"])) / consts.N_F
                )
                tie = is_stall_tie(consts, Decimal(sc["j_plus"]), Decimal(sc["j_minus"]))
                seg_bounds.append(
                    {
                        "from_frac": seg["from_frac"],
                        "to_frac": seg["to_frac"],
                        "e_bar": e_bar,
                        "e_rates": e_rates,
                        "J_plus": jp_fmol,
                        "J_minus": jm_fmol,
                        "fwd_small": (not tie) and (jp_fmol < jm_fmol),
                        "rev_small": (not tie) and (jm_fmol < jp_fmol),
                    }
                )
            else:
                seg_bounds.append(
                    {
                        "from_frac": seg["from_frac"],
                        "to_frac": seg["to_frac"],
                        "e_bar": Decimal(0),
                        "e_rates": {sname: Decimal(0) for sname in RATE_ERROR_FREE_KEYS},
                    }
                )

    out_idx_map = {t_f: idx for idx, t_f in enumerate(out_fracs)}

    def _check_held_row(
        t_f: Fraction,
        h_f_cur: Fraction,
        st_vals: tuple[float, float, float, float, float, float, float, float],
    ) -> None:
        nonlocal max_frac
        if t_f not in out_idx_map:
            return
        oi = out_idx_map[t_f]
        th_v, dh_v, wx_v, wp_v, qk_v, fwd_v, rev_v, gap_v = st_vals
        seg_now = _active_seg(t_f)
        tau_now = float(seg_now["tau"])
        if turned:
            w0_now = -theta_step * tau_now / kbt_pnnm
            j_now = _bisect_root_f64(bp, bm, lam, w0_now, r, x)
            omega_now = theta_step * j_now
            row_vals = {
                "theta": th_v,
                "omega": omega_now,
                "drag_heat": dh_v,
                "external_work": wx_v,
                "population_work": wp_v,
                "kinetic_heat": qk_v,
                "forward": fwd_v,
                "reverse": rev_v,
                GAP_SERIES: gap_v,
            }
        else:
            omega_now = (tau_now / gamma) if (tau_now != 0.0 and gamma != 0.0) else 0.0
            row_vals = {
                "theta": th_v,
                "omega": omega_now,
                "drag_heat": dh_v,
                "external_work": wx_v,
            }

        with localcontext() as ctx:
            ctx.prec = consts.prec
            theta_dec = (
                consts.TWO_PI / Decimal(int(world["population"]["steps_per_turn"]))
                if turned
                else Decimal(0)
            )
            for sname, fval in row_vals.items():
                s_cls = ref_world["series"][sname]["class"][oi]
                if s_cls != "R":
                    continue
                v_ref = Decimal(ref_world["series"][sname]["value"][oi])
                a_ref = Decimal(ref_world["series"][sname]["accuracy"][oi])
                s_ref = Decimal(ref_world["series"][sname]["scale"][oi])
                err = abs(d_float(fval) - v_ref)
                bound = compute_e_y_held_full(
                    consts,
                    seg_bounds,
                    sname,
                    t_f,
                    h_f_cur,
                    s_ref,
                    a_ref,
                    turned,
                    theta_dec,
                    seg_now["index"],
                )
                if bound > 0:
                    frac = err / bound
                    if frac > max_frac:
                        max_frac = frac

    for h_s in steps_s:
        h_f = Fraction(h_s)
        n_steps = (end_f / h_f).numerator
        theta = drag_heat = ext_work = pop_work = kin_heat = fwd = rev = gap_max = 0.0

        _check_held_row(
            Fraction(0), h_f, (theta, drag_heat, ext_work, pop_work, kin_heat, fwd, rev, gap_max)
        )
        for step_i in range(n_steps):
            t_n = step_i * h_f
            t_next = (step_i + 1) * h_f
            seg = _active_seg(t_n)
            tau_x = float(seg["tau"])
            if turned:
                w0 = -theta_step * tau_x / kbt_pnnm
                j = _bisect_root_f64(bp, bm, lam, w0, r, x)
                w = w0 + r * j
                jp = bp * math.exp(-lam * w)
                jm = bm * math.exp((1.0 - lam) * w)
                j_eval = jp - jm
                omega = theta_step * j
                theta += h_s * omega
                drag_heat += h_s * (n_r * gamma * omega * omega * 1e-9)
                ext_work += h_s * (n_r * tau_x * omega * 1e-9)
                pop_work += h_s * (n_r * kbt_pnnm * j_eval * w * 1e-9)
                kin_heat += h_s * (-n_r * kbt_pnnm * j_eval * (x + w) * 1e-9)
                f_t = h_s * (jp * n_r / n_f)
                b_t = h_s * (jm * n_r / n_f)
                net_step = h_s * (j_eval * n_r / n_f)
                f_c, b_c, g_step = _close_one_way_f64(f_t, b_t, net_step)
                fwd += f_c
                rev += b_c
                if g_step > gap_max:
                    gap_max = g_step
            else:
                omega = (tau_x / gamma) if (tau_x != 0.0 and gamma != 0.0) else 0.0
                theta += h_s * omega
                drag_heat += h_s * (n_r * gamma * omega * omega * 1e-9)
                ext_work += h_s * (n_r * tau_x * omega * 1e-9)
            _check_held_row(
                t_next, h_f, (theta, drag_heat, ext_work, pop_work, kin_heat, fwd, rev, gap_max)
            )

    return max_frac


def emulate_f64_arm4(
    world: dict[str, Any],
    steps_s: list[float],
    ref_world: dict[str, Any],
    ref_case: dict[str, Any],
    s_m_by_out: list[Decimal],
    consts: Constants,
) -> Decimal:
    """Binary64 ARS(2,2,2) emulation for Arm 4 C4.2 own-row identities and starts (Check 10)."""
    p = make_arm4_params(world, consts)
    gamma_a = 1.0 - 1.0 / math.sqrt(2.0)
    delta = 1.0 - 1.0 / (2.0 * gamma_a)
    one_m_delta = 1.0 - delta

    v_p = float(world["ion"]["volumes_pL"]["P"])
    v_n = float(world["ion"]["volumes_pL"]["N"])
    c_p0 = float(world["ion"]["start_mM"]["P"])
    c_n0 = float(world["ion"]["start_mM"]["N"])
    n_p0 = v_p * c_p0
    n_n0 = v_n * c_n0
    z = float(world["ion"]["valence"])
    c_cap = float(world["membrane"]["capacitance_pF"])
    v0 = float(world["membrane"]["start_voltage_mV"])
    t_kelvin = float(world["temperature_K"])
    kbt_j = 1.380649e-23 * t_kelvin
    kbt_pnnm = kbt_j * 1e21
    n_a = 6.02214076e23
    e_ch = 1.602176634e-19
    f_const = n_a * e_ch
    n_f = 602214076.0
    pop = world["population"]
    spt = int(pop["steps_per_turn"])
    theta_step = (2.0 * math.pi) / float(spt)
    kap = float(pop["capacity_fmol_s"])
    lam = float(pop["load_share"])
    zeta = float(pop["voltage_share"])
    n_r = float(world["rotor"]["count"])
    drag_val = float(world["rotor"]["drag"]["value"])
    gamma = drag_val if world["rotor"]["drag"]["per"] == "rad_per_s" else drag_val / (2.0 * math.pi)
    r = theta_step * theta_step * gamma / kbt_pnnm

    end_f = p.end_frac
    out_fracs = [Fraction(t) for t in world["outputs_s"]]
    out_idx_map = {t_f: idx for idx, t_f in enumerate(out_fracs)}

    # Ceiling e_{j,max}, w_max, and start e_j
    max_b = ref_case["max"]
    e_j_max = compute_e_j(
        consts,
        Decimal(max_b["j_free_fprime"]),
        Decimal(1),
        Decimal(max_b["j_star"]),
        Decimal(max_b["j_plus"]),
        Decimal(max_b["j_minus"]),
    )
    w_max = Decimal(max_b["w"])
    st_b = ref_case["start"]
    e_j_start = compute_e_j(
        consts,
        Decimal(st_b["j_free_fprime"]),
        Decimal(1),
        Decimal(st_b["j_star"]),
        Decimal(st_b["j_plus"]),
        Decimal(st_b["j_minus"]),
    )

    def _stage_f64(n_p: float, n_n: float, tau_x: float, locked: int) -> tuple[float, ...]:
        m_val = n_n - n_n0
        v_pn = v0 - z * f_const * m_val / c_cap
        if locked == 1:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, v_pn)
        c_p = n_p / v_p
        c_n = n_n / v_n
        psi = e_ch * v_pn * 1e-3 / kbt_j
        x = math.log(c_n / c_p) - z * psi
        w0 = -theta_step * tau_x / kbt_pnnm
        bp = kap * c_p * math.exp(zeta * z * psi) * n_f / n_r
        bm = kap * c_n * math.exp(-(1.0 - zeta) * z * psi) * n_f / n_r
        j = _bisect_root_f64(bp, bm, lam, w0, r, x)
        w = w0 + r * j
        jp = bp * math.exp(-lam * w)
        jm = bm * math.exp((1.0 - lam) * w)
        j_eval = jp - jm
        omega = theta_step * j
        j_net = j_eval * n_r / n_f
        d_drag = n_r * gamma * omega * omega * 1e-9
        d_wx = n_r * tau_x * omega * 1e-9
        d_wp = n_r * kbt_pnnm * j_eval * w * 1e-9
        return (j_net, omega, d_drag, d_wx, d_wp, omega, v_pn)

    max_frac = Decimal(0)

    def _check_arm4_row(
        step_i: int,
        t_f: Fraction,
        st_vals: tuple[float, float, float, float, float, float],
    ) -> None:
        nonlocal max_frac
        if t_f not in out_idx_map:
            return
        oi = out_idx_map[t_f]
        np_v, nn_v, th_v, dh_v, wx_v, wp_v = st_vals
        seg_now = _arm4_segment_at_time(p, t_f)
        _, omega_now, _, _, _, _, v_pn_now = _stage_f64(
            np_v, nn_v, float(seg_now["tau"]), seg_now["lock"]
        )
        with localcontext() as ctx:
            ctx.prec = consts.prec
            s_cnt = Decimal(step_i)
            t_dec = d_frac(t_f, consts.prec)
            k4_s_u = Decimal(CEILING_K4) * (s_cnt + Decimal(1)) * consts.U

            # Material identity
            res_mat = abs(d_float(np_v) + d_float(nn_v) - d_float(n_p0) - d_float(n_n0))
            bnd_mat = k4_s_u * (p.n_p0 + p.n_n0)
            max_frac = max(max_frac, res_mat / bnd_mat)

            # Turns identity
            s_theta = Decimal(ref_world["series"]["theta"]["scale"][oi])
            s_m_exact = s_m_by_out[oi]
            res_turns = abs(
                d_float(th_v) - p.theta_step * p.nf_over_nr * (d_float(nn_v) - d_float(n_n0))
            )
            bnd_turns = (
                k4_s_u * (s_theta + p.theta_step * p.nf_over_nr * (p.n_n0 + s_m_exact))
                + Decimal(2) * p.theta_step * e_j_max * t_dec
            )
            if bnd_turns > 0:
                max_frac = max(max_frac, res_turns / bnd_turns)

            # Rotor energy identity
            s_wp = Decimal(ref_world["series"]["population_work"]["scale"][oi])
            s_wx = Decimal(ref_world["series"]["external_work"]["scale"][oi])
            s_d = Decimal(ref_world["series"]["drag_heat"]["scale"][oi])
            res_re = abs(d_float(wp_v) + d_float(wx_v) - d_float(dh_v))
            bnd_re = (
                k4_s_u * (s_wp + s_wx + s_d)
                + Decimal(2)
                * p.n_r
                * p.thermal.kBT_pNnm
                * w_max
                * e_j_max
                * t_dec
                * consts.PN_NM_TO_PJ
            )
            if bnd_re > 0:
                max_frac = max(max_frac, res_re / bnd_re)

            # Starts at t = 0
            if step_i == 0:
                max_frac = max(
                    max_frac, abs(d_float(np_v) - p.n_p0) / (Decimal(4) * consts.U * p.n_p0)
                )
                max_frac = max(
                    max_frac, abs(d_float(nn_v) - p.n_n0) / (Decimal(4) * consts.U * p.n_n0)
                )
                max_frac = max(max_frac, abs(d_float(v_pn_now) - p.v0) / Decimal("1e-6"))
                w0_ref = Decimal(ref_world["series"]["omega"]["value"][0])
                a0_ref = Decimal(ref_world["series"]["omega"]["accuracy"][0])
                bnd_w0 = (
                    p.theta_step * e_j_start + Decimal(K_OMEGA) * consts.U * abs(w0_ref) + a0_ref
                )
                max_frac = max(max_frac, abs(d_float(omega_now) - w0_ref) / bnd_w0)

    for h_s in steps_s:
        h_f = Fraction(h_s)
        n_steps = (end_f / h_f).numerator
        n_p = n_p0
        n_n = n_n0
        theta = drag_heat = ext_work = pop_work = 0.0

        _check_arm4_row(0, Fraction(0), (n_p, n_n, theta, drag_heat, ext_work, pop_work))
        for step_i in range(n_steps):
            t_n = step_i * h_f
            t_next = (step_i + 1) * h_f
            seg = _arm4_segment_for_interval(p, t_n, t_next)
            if seg["lock"] == 0:
                tau_x = float(seg["tau"])
                j1, om1, d1, wx1, wp1, _, _ = _stage_f64(n_p, n_n, tau_x, 0)
                n_p2 = n_p - gamma_a * h_s * j1
                n_n2 = n_n + gamma_a * h_s * j1
                j2, om2, d2, wx2, wp2, _, _ = _stage_f64(n_p2, n_n2, tau_x, 0)
                dm = h_s * (delta * j1 + one_m_delta * j2)
                n_p -= dm
                n_n += dm
                theta += h_s * (delta * om1 + one_m_delta * om2)
                drag_heat += h_s * (delta * d1 + one_m_delta * d2)
                ext_work += h_s * (delta * wx1 + one_m_delta * wx2)
                pop_work += h_s * (delta * wp1 + one_m_delta * wp2)
            _check_arm4_row(step_i + 1, t_next, (n_p, n_n, theta, drag_heat, ext_work, pop_work))

    return max_frac
