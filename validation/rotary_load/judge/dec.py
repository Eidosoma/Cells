"""Decimal arithmetic for the judge, and the bit-level predicates of class E.

CRITERIA.md section 4 asks for decimal at 50 significant digits, never binary64. The judge works at
PREC = 90 digits, which holds every difference between an engine double (converted exactly) and a 40-digit
reference string without loss; every tolerance it forms is many orders above 10**-90 of its magnitude.
"""

import decimal
import math
import struct
from decimal import Decimal
from fractions import Fraction

PREC = 90


def _context():
    return decimal.Context(prec=PREC, rounding=decimal.ROUND_HALF_EVEN, Emax=10 ** 6, Emin=-(10 ** 6),
                           traps=[decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow])


decimal.setcontext(_context())


def use_context():
    """Set the judge's context on the calling thread (decimal contexts are thread-local)."""
    decimal.setcontext(_context())


ZERO = Decimal(0)
ONE = Decimal(1)
TWO = Decimal(2)
TEN = Decimal(10)
# u = 2**-53, binary64's unit roundoff (LAWS.md section 0); exact in decimal.
U = Decimal(1) / Decimal(2 ** 53)


def _atan_inv(x, prec):
    """arctan(1/x) for an integer x > 1, to prec digits."""
    with decimal.localcontext() as c:
        c.prec = prec + 10
        x = Decimal(x)
        x2 = x * x
        term = Decimal(1) / x
        total = term
        n = 1
        sign = -1
        eps = Decimal(10) ** (-(prec + 8))
        while True:
            term = term / x2
            t = term / (2 * n + 1)
            if t < eps:
                break
            total += sign * t
            sign = -sign
            n += 1
        return total


def _pi(prec):
    with decimal.localcontext() as c:
        c.prec = prec + 10
        v = 16 * _atan_inv(5, prec) - 4 * _atan_inv(239, prec)
    with decimal.localcontext() as c:
        c.prec = prec
        return +v


PI = _pi(PREC + 10)
TWO_PI = 2 * PI
LN2 = Decimal(2).ln()


def D(x):
    """The exact decimal value of a JSON number or a decimal string (a double converts exactly)."""
    if isinstance(x, bool):
        raise TypeError("a boolean is not a number")
    if isinstance(x, Decimal):
        return x
    if isinstance(x, (int, float)):
        if isinstance(x, float) and not math.isfinite(x):
            raise ValueError("non-finite")
        return Decimal(x)
    if isinstance(x, str):
        d = Decimal(x)
        if not d.is_finite():
            raise ValueError("non-finite")
        return d
    raise TypeError("not a number: %r" % (x,))


def is_number(v):
    """A JSON number: an int or a float, never a boolean (JSON booleans parse as bool)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def is_finite_number(v):
    return is_number(v) and (not isinstance(v, float) or math.isfinite(v))


def is_decimal_string(v):
    if not isinstance(v, str):
        return False
    try:
        d = Decimal(v)
    except decimal.InvalidOperation:
        return False
    return d.is_finite()


def as_double(v):
    """A JSON number as the double the engine wrote (an int is exact when it fits)."""
    return float(v)


def bits(v):
    """The binary64 bit pattern of a JSON number."""
    return struct.pack("<d", float(v))


def same_bits(a, b):
    """Bit for bit, the sign of zero included (READOUTS.md section 3, class E's second form)."""
    if not (is_number(a) and is_number(b)):
        return False
    return bits(a) == bits(b)


def is_zero_either_sign(v):
    """Equal to zero, of either sign (class E's first form). 2**-1074 is not zero."""
    return is_number(v) and float(v) == 0.0


def unit40(d):
    """One unit in the 40th significant digit of a decimal value (a reference string's rounding)."""
    d = D(d)
    if d == 0:
        return ZERO
    return TEN ** (d.adjusted() - 39)


def last_digit_unit(numstr):
    """10**(E - f): f the digits printed after the point, E the printed exponent (CRITERIA.md 3.6, M2)."""
    s = numstr.strip()
    if s and s[0] in "+-":
        s = s[1:]
    mant, exp = s, 0
    for sep in ("e", "E"):
        if sep in s:
            mant, e = s.split(sep, 1)
            exp = int(e)
            break
    f = len(mant.split(".", 1)[1]) if "." in mant else 0
    return TEN ** (exp - f)


def frac(v):
    """The exact rational of a literal (a Lit keeps its decimal literal) or of a double."""
    lit = getattr(v, "lit", None)
    if lit is not None:
        return Fraction(Decimal(lit))
    if isinstance(v, bool):
        raise TypeError("a boolean is not a time")
    if isinstance(v, int):
        return Fraction(v)
    if isinstance(v, float):
        return Fraction(v)
    if isinstance(v, Decimal):
        return Fraction(v)
    if isinstance(v, Fraction):
        return v
    raise TypeError("not a time: %r" % (v,))


def same_time(a, b):
    """Two times or steps as the same double: a row's double against a literal's (the literal's nearest double),
    so that a decimal grid such as 0.01 matches (CRITERIA.md section 1 forms S on the literals)."""
    if a is None or b is None:
        return a is None and b is None
    return float(a) == float(b)


def fdec(fr):
    """A Fraction as a decimal (at the judge's precision)."""
    return Decimal(fr.numerator) / Decimal(fr.denominator)


def log2(d):
    return D(d).ln() / LN2


def dstr(d, digits=6):
    """A short printed form for the record."""
    if d is None:
        return None
    if isinstance(d, Decimal):
        if not d.is_finite():
            return str(d)
        return format(d, ".%de" % (digits - 1))
    return repr(d)
