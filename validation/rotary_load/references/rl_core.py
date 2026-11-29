"""Decimal numerics and the laws of LAWS.md, for the rotary-load-v1 references.

Written from validation/rotary_load/spec/ alone (code-blind). Every value is computed in the standard
library's decimal; no engine code, test or other validation module is read or imported.
"""
from decimal import Decimal as D, Context, getcontext, localcontext, ROUND_HALF_EVEN, ROUND_UP, ROUND_FLOOR
from fractions import Fraction

WORK_PREC = 100          # arms 3, 5, 6, the roots and closed forms
POOL_PREC = 70           # arm 4's trajectories (>= 60, README.md)
getcontext().prec = WORK_PREC

# LAWS.md section 0: the constants, read as their literal decimals
N_A = D('6.02214076e23')
K_B = D('1.380649e-23')
E_CH = D('1.602176634e-19')
N_F = D(602214076)
CONSTANTS_LITERAL = {"N_A": "6.02214076e23", "k_B": "1.380649e-23", "e": "1.602176634e-19", "n_f": "602214076"}
U = D(1) / D(9007199254740992)          # 2^-53, exact at this precision
F_FARADAY = N_A * E_CH                   # C/mol, exact

# the engine constants' ceilings (LAWS.md 9.4, CRITERIA.md 11)
L_BR = 52
C_PLUS = D(1024)
C_MINUS = D(1024)
K_ACC = D(32)
K_OMEGA = D(8)
K_4 = D(64) + C_PLUS + C_MINUS
ACC_FLOOR = D('5e-39')     # every published accuracy's floor, relative to max(scale, |value|)


def dbl(x):
    """The exact value of a declared number's double (ints exactly)."""
    if isinstance(x, bool):
        raise TypeError("boolean where a number is declared")
    if isinstance(x, int):
        return D(x)
    if isinstance(x, float):
        return D(x)
    raise TypeError(repr(x))


def frac(x):
    """The exact rational of a declared double, for exact time arithmetic."""
    return Fraction(x)


# ---------------------------------------------------------------------------------------------- pi

def _pi_at(prec):
    with localcontext() as ctx:
        ctx.prec = prec + 10
        three = D(3)
        lasts, t, s, n, na, d, da = 0, three, 3, 1, 0, 0, 24
        while s != lasts:
            lasts = s
            n, na = n + na, na + 8
            d, da = d + da, da + 32
            t = (t * n) / d
            s += t
    return s


_PI = _pi_at(160)


def pi():
    return +_PI


def pi_machin(prec=150):
    """An independent pi (Machin), for the self-check."""
    with localcontext() as ctx:
        ctx.prec = prec + 10

        def arctan_inv(x):
            x = D(x)
            x2 = x * x
            term = 1 / x
            total = term
            k = 1
            sign = -1
            eps = D(10) ** (-(prec + 5))
            while True:
                term = term / x2
                delta = term / (2 * k + 1)
                if delta < eps:
                    break
                total += sign * delta
                sign = -sign
                k += 1
            return total
        val = 4 * (4 * arctan_inv(5) - arctan_inv(239))
    return val


# ------------------------------------------------------------------------------------- Lambert W

def lambert_w(z):
    """Principal branch W(z) for z > 0, by Halley's iteration in the current context."""
    z = +z
    if z <= 0:
        raise ValueError("lambert_w needs z > 0 here")
    prec = getcontext().prec
    if z < 1:
        w = z / (1 + z)
    else:
        l1 = z.ln()
        l2 = l1.ln() if l1 > 1 else D(0)
        w = l1 - l2 + (l2 / l1 if l1 > 0 else D(0))
        if w <= 0:
            w = D('0.5')
    eps = D(10) ** (-(prec - 4))
    for _ in range(500):
        ew = w.exp()
        f = w * ew - z
        wp1 = w + 1
        denom = ew * wp1 - (w + 2) * f / (2 * wp1)
        dw = f / denom
        w = w - dw
        if abs(dw) <= eps * abs(w):
            # one more step at full precision
            ew = w.exp()
            f = w * ew - z
            wp1 = w + 1
            w = w - f / (ew * wp1 - (w + 2) * f / (2 * wp1))
            return w
    raise ArithmeticError("lambert_w did not converge")


# ----------------------------------------------------------------------------------- the root

class Root:
    """The loop's root of LAWS.md section 3 at one state, with its stage values."""
    __slots__ = ("j", "jfree", "jp", "jm", "fprime", "w", "f_resid", "iters")

    def __init__(self, j, jfree, jp, jm, fprime, w, f_resid, iters):
        self.j, self.jfree, self.jp, self.jm = j, jfree, jp, jm
        self.fprime, self.w, self.f_resid, self.iters = fprime, w, f_resid, iters


def j_free_of(bp, bm, w0, lam):
    return bp * (-lam * w0).exp() - bm * ((1 - lam) * w0).exp()


def _terms(bp, bm, w0, r, lam, j):
    u = w0 + r * j
    if lam == 0:
        ep = D(1)
        em = u.exp()
    elif lam == 1:
        ep = (-u).exp()
        em = D(1)
    elif lam + lam == 1:
        em = (u / 2).exp()
        ep = 1 / em
    else:
        ep = (-lam * u).exp()
        em = ((1 - lam) * u).exp()
    return bp * ep, bm * em, u


def solve_root(bp, bm, w0, r, lam, guess=None, max_iter=400):
    """The bracketed root: safeguarded Newton inside [0, j_free], f increasing (f' >= 1)."""
    prec = getcontext().prec
    jfree = j_free_of(bp, bm, w0, lam)
    if jfree == 0:
        j = jfree
        jp, jm, u = _terms(bp, bm, w0, r, lam, j)
        fp = 1 + r * (lam * jp + (1 - lam) * jm)
        return Root(j, jfree, jp, jm, fp, u, j - jp + jm, 0)
    lo, hi = (D(0), jfree) if jfree > 0 else (jfree, D(0))
    if guess is not None and lo <= guess <= hi:
        j = +guess
    else:
        j = (lo + hi) / 2
    eps = D(10) ** (-(prec - 6))
    it = 0
    done = 0
    while it < max_iter:
        it += 1
        jp, jm, u = _terms(bp, bm, w0, r, lam, j)
        f = j - jp + jm
        if f > 0:
            hi = j
        elif f < 0:
            lo = j
        else:
            break
        fp = 1 + r * (lam * jp + (1 - lam) * jm)
        jn = j - f / fp
        if jn < lo or jn > hi:
            jn = (lo + hi) / 2
        step = abs(jn - j)
        j = jn
        if step <= eps * (abs(j) + jp + jm):
            done += 1
            if done >= 2:
                break
    jp, jm, u = _terms(bp, bm, w0, r, lam, j)
    fp = 1 + r * (lam * jp + (1 - lam) * jm)
    return Root(j, jfree, jp, jm, fp, u, j - jp + jm, it)


def f_of(bp, bm, w0, r, lam, j):
    jp, jm, _ = _terms(bp, bm, w0, r, lam, j)
    return j - jp + jm


def closed_form_root(bp, bm, w0, r, lam):
    """LAWS.md section 3's closed forms (gamma = 0; lambda = 0; lambda = 1), else None."""
    if r == 0:
        return j_free_of(bp, bm, w0, lam)
    if lam == 0:
        return bp - lambert_w(r * bm * (w0 + r * bp).exp()) / r
    if lam == 1:
        return lambert_w(r * bp * (r * bm - w0).exp()) / r - bm
    return None


def e_j_bar(jfree_fprime, jstar_abs, jp, jm, l_br=L_BR, cp=C_PLUS, cm=C_MINUS):
    """LAWS.md 9.1: e_j at the given engine constants (the ceilings by default)."""
    return (D(2) ** (-l_br)) * jfree_fprime + U * (4 * jstar_abs + (2 * cp + 4) * jp + (2 * cm + 4) * jm)


# ---------------------------------------------------------------------------------- formatting

_C40 = Context(prec=40, rounding=ROUND_HALF_EVEN)
_C3UP = Context(prec=3, rounding=ROUND_UP)


def round40(x):
    return _C40.plus(x)


def s40(x):
    """A value as a decimal string of 40 significant digits ("0" for an exact zero)."""
    if x == 0:
        return "0"
    q = _C40.plus(x)
    return format(q, '.39e')


def acc3(a):
    """An accuracy (absolute bound), to three digits, rounded up."""
    if a == 0:
        return "0"
    if a < 0:
        raise ValueError("negative accuracy")
    q = _C3UP.plus(a)
    return format(q, '.2e')


def half_ulp40(x):
    """Half a unit in the 40th significant digit of x."""
    if x == 0:
        return D(0)
    e = abs(x).adjusted()
    return D(5) * D(10) ** (e - 40)


def pub_accuracy(x_hp, extra):
    """Accuracy of the 40-digit string of x_hp: its rounding plus the computation's own bound."""
    if x_hp == 0:
        return extra
    return abs(round40(x_hp) - x_hp) + extra


# -------------------------------------------------------------------------------- Gauss-Legendre

_GL_CACHE = {}


def gauss_legendre(n, prec):
    key = (n, prec)
    if key in _GL_CACHE:
        return _GL_CACHE[key]
    import math
    with localcontext() as ctx:
        ctx.prec = prec + 20
        nodes, weights = [], []
        eps = D(10) ** (-(prec + 15))
        for i in range(1, n + 1):
            x = D(repr(math.cos(math.pi * (i - 0.25) / (n + 0.5))))
            for _ in range(200):
                p0, p1 = D(1), x
                for k in range(2, n + 1):
                    p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
                dp = n * (x * p1 - p0) / (x * x - 1)
                dx = p1 / dp
                x -= dx
                if abs(dx) < eps:
                    break
            p0, p1 = D(1), x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            nodes.append(x)
            weights.append(2 / ((1 - x * x) * dp * dp))
    with localcontext() as ctx:
        ctx.prec = prec
        nodes = [+x for x in nodes]
        weights = [+w for w in weights]
    _GL_CACHE[key] = (nodes, weights)
    return nodes, weights


# ----------------------------------------------------------------------------------- schedules

def segments_of(block):
    """The merged torque and lock schedules' segments (SPEC.md 0): [(t0, t1, tau, locked)],
    t0, t1 as Fractions, the last t1 the horizon (included)."""
    end = frac(block["end_s"])
    times = set()
    for t, _ in block["torque_pN_nm"]:
        times.add(frac(t))
    for t, _ in block["lock"]:
        times.add(frac(t))
    ts = sorted(times)
    if ts[0] != 0:
        raise ValueError("a schedule must start at 0")
    segs = []
    for i, t0 in enumerate(ts):
        t1 = ts[i + 1] if i + 1 < len(ts) else end
        tau = None
        for t, v in block["torque_pN_nm"]:
            if frac(t) <= t0:
                tau = v
        lk = None
        for t, v in block["lock"]:
            if frac(t) <= t0:
                lk = v
        segs.append((t0, t1, tau, lk))
    return segs


def segment_index_at(segs, t):
    """The segment in force at time t (a schedule's time starts its segment; the last holds the horizon)."""
    t = Fraction(t)
    for k, (t0, t1, _, _) in enumerate(segs):
        last = (k == len(segs) - 1)
        if t0 <= t and (t < t1 or (last and t <= t1)):
            return k
    raise ValueError("time outside the schedule: %r" % t)


def overlap(t0, t1, t):
    """Each segment's overlap with [0, t], as a Fraction."""
    hi = min(t1, t)
    return hi - t0 if hi > t0 else Fraction(0)


def dec_frac(q):
    """A Fraction as a Decimal (exact for the dyadic times used here, else at context precision)."""
    return D(q.numerator) / D(q.denominator)
