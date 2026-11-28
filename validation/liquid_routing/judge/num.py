"""Exact arithmetic for everything the judge forms: tolerances, scales and the run's own identities.

Every declared real is read as the exact value of its double (SPEC.md §0). Everything is done in ``decimal``
at 100 digits, so the judge's own rounding sits far below every tolerance it compares with.
"""

import math
import struct
from decimal import Decimal, Context, ROUND_HALF_EVEN, ROUND_CEILING, InvalidOperation
from fractions import Fraction

CTX = Context(prec=100, rounding=ROUND_HALF_EVEN, Emax=999999, Emin=-999999)

ZERO = Decimal(0)
ONE = Decimal(1)
TWO = Decimal(2)
U = CTX.divide(ONE, Decimal(2) ** 53)  # binary64's unit roundoff, exact (LAWS.md §0)

N_A_LITERAL = "6.02214076e23"
K_B_LITERAL = "1.380649e-23"
SITES_PER_FMOL = Decimal(602214076)  # N_A × 10⁻¹⁵ exactly (amendment 5, V8)


def dec(value):
    """The exact Decimal of a double, an integer, or a decimal string."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise TypeError("a boolean is not a number")
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("non-finite")
        return Decimal(value)
    if isinstance(value, str):
        try:
            result = Decimal(value)
        except InvalidOperation:
            raise ValueError("not a decimal string: %r" % value)
        if not result.is_finite():
            raise ValueError("non-finite")
        return result
    raise TypeError("not a number: %s" % type(value).__name__)


def dec_of_literal(value):
    """A declared input: the exact value of its nearest double (SPEC.md §0)."""
    if isinstance(value, str):
        return dec(float(value))
    return dec(float(value))


def add(*terms):
    total = ZERO
    for term in terms:
        total = CTX.add(total, term)
    return total


def sub(a, b):
    return CTX.subtract(a, b)


def mul(*factors):
    result = ONE
    for factor in factors:
        result = CTX.multiply(result, factor)
    return result


def div(a, b):
    return CTX.divide(a, b)


def ln(x):
    return CTX.ln(x)


def log2(x):
    return CTX.divide(CTX.ln(x), CTX.ln(TWO))


def absd(x):
    return CTX.abs(x)


def pow2(k):
    return CTX.power(TWO, k)


def bits(value):
    """The binary64 bit pattern of a double, the sign of zero included (class E)."""
    return struct.pack(">d", value)


def same_bits(a, b):
    return bits(a) == bits(b)


def is_plus_zero(value):
    return isinstance(value, float) and bits(value) == bits(0.0)


def literal(value):
    """A registered value as the decimal its literal writes (amendment 7, item 7): a number read from an inputs file
    keeps its literal's text (``sjson.Lit``); an integer, a Decimal or a decimal string is itself; a bare double is
    read by its shortest repr, which is the literal ``json.dumps`` and Python's source write for it."""
    if isinstance(value, bool):
        raise TypeError("a boolean is not a number")
    text = getattr(value, "text", None)
    if text is not None:
        return Decimal(text)
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite")
        return Decimal(repr(value))
    if isinstance(value, str):
        return Decimal(value)
    raise TypeError("not a number: %s" % type(value).__name__)


def steps_on_grid(t, h):
    """S = t/h from the registered grid (CRITERIA.md §1), or None where h does not divide t.

    Amendment 7, item 7 (it replaces reading J19's 10⁻⁹ relative): h divides t where t/h is an integer in exact
    arithmetic on the registered values, read as decimals (``literal``); S is that integer, and no tolerance enters.
    The callers pass registered values only: S is never read from a table."""
    ratio = Fraction(literal(t)) / Fraction(literal(h))
    if ratio.denominator != 1:
        return None
    return int(ratio)


def multiple_of(t, h):
    return steps_on_grid(t, h) is not None


# --- Counts and rounding bounds (LAWS.md §9, CRITERIA.md §1, amendment 5 V8) ----------------------

M_F = 40


def m_n(H):
    return 2 * (H + 18)


def m_q(H):
    return 6 * H + 106


M_4 = M_F + 50


def m_h(H, N):
    return 24 + 2 * H * (N + 1)


M_SITES = 64


def e_round(m, S, s):
    """m (S + 1) u s."""
    return mul(Decimal(m), Decimal(S + 1), U, s)


def event_term(s, count=1):
    """An event adds 8 u s, once (CRITERIA.md §1). The reading note's J12, as the lead ruled its scope: every event
    in TABLE's sense, an exchange or one of arm 4's deliveries, adds 8 u s once to every quantity whose path crosses
    it, so ``count`` is the number of events the quantity's path crosses."""
    return mul(Decimal(8 * count), U, s)


# --- Thermodynamics (LAWS.md §0, §1, §3; amendment 5 R9) -----------------------------------------


def gas_constant_times(temperature_K):
    """RT in pJ/fmol: R·T/1000 with R the product of N_A's and k_B's doubles (amendment 5, R9)."""
    R = mul(dec(float(N_A_LITERAL)), dec(float(K_B_LITERAL)))
    return div(mul(R, dec(temperature_K)), Decimal(1000))


def free_energy(RT, n, V):
    """F(n, V) = RT n (ln(n/V) − 1), with F(0, ·) = 0. None where it is not formed (n < 0, or n > 0 in no volume)."""
    if n == 0:
        return ZERO
    if n < 0 or V <= 0:
        return None
    return mul(RT, n, sub(ln(div(n, V)), ONE))


def phi(r):
    if r == 0:
        return ONE
    return add(sub(mul(r, ln(r)), r), ONE)


def exchange_heat(RT, n, V, f, x):
    """H_ev of LAWS.md §3 for one species: RT [(1 − f) n ln(c/c′) + f V x ln(x/c′)]."""
    c = div(n, V)
    n_after = add(mul(sub(ONE, f), n), mul(f, V, x))
    c_after = div(n_after, V)
    if c <= 0 or c_after <= 0 or x < 0:
        return None
    first = ZERO if n == 0 else mul(sub(ONE, f), n, ln(div(c, c_after)))
    second = ZERO if x == 0 else mul(f, V, x, ln(div(x, c_after)))
    return mul(RT, add(first, second))


def two_well_rate(PA, V1, V2):
    """k = PA (1/V₁ + 1/V₂) (LAWS.md §1)."""
    return mul(PA, add(div(ONE, V1), div(ONE, V2)))


def two_well_limit(n1, n2, V1, V2):
    """M∞ = (c₁ − c₂) / (1/V₁ + 1/V₂) (LAWS.md §1)."""
    return div(sub(div(n1, V1), div(n2, V2)), add(div(ONE, V1), div(ONE, V2)))


def scheme_step(n1, n2, V1, V2, PA, h):
    """The published scheme's one step on two wells: c₁ − c₂ times R(z) = 1 − z + z²/2 (LAWS.md §2)."""
    z = mul(two_well_rate(PA, V1, V2), h)
    moved = mul(two_well_limit(n1, n2, V1, V2), sub(z, div(mul(z, z), TWO)))
    return sub(n1, moved), add(n2, moved)


def fmt(value, digits=20):
    """A Decimal as a string with a fixed number of significant digits, for the record."""
    if value is None:
        return None
    if isinstance(value, float):
        value = Decimal(value)
    if not isinstance(value, Decimal):
        return value
    if value.is_nan():
        return "NaN"
    if value.is_infinite():
        return "Infinity" if value > 0 else "-Infinity"
    if value == 0:
        return "0"
    return "{:.{p}E}".format(value, p=digits - 1)


def ratio(statistic, tolerance):
    if statistic is None or tolerance is None:
        return None
    if tolerance == 0:
        return ZERO if statistic == 0 else Decimal("Infinity")
    return div(statistic, tolerance)


def ceil_div(a, b):
    return CTX.divide(a, b).to_integral_value(rounding=ROUND_CEILING)
