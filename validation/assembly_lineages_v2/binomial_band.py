"""An exact binomial band for counts over independent lanes (FR-60; docs/STATE_ENERGY_WORK_DESIGN.md §6).

FR-60's rows count how many of M independent one-carrier lanes hold their carrier in a state at a
change: a Binomial(M, p) count, with p the closed form's. The spread z of `agreement.py` is
degenerate there (for one carrier s² is a function of the mean, and at p = ½ its z is far from
normal), so the count takes an exact band instead. `agreement.py` stays as FR-47's registered tag
pinned it.

**The band** at level α is the largest central [lo, hi] outside which each tail holds at most α/2:
lo is the largest k with P(X < k) ≤ α/2, and hi the smallest k with P(X > k) ≤ α/2. A row asserts
the pass band (level 1e-5), and a plant must land outside the fail band (level 1e-9). The seeds are
fixed in the tests, so a level is a prior over their choice.

The probabilities are exact to rounding: each term is exp of a log-pmf from math.lgamma, and the
tails are summed from their far ends, smallest first.
"""

import math


def log_pmf(m, p, k):
    """ln P(X = k) for X ~ Binomial(m, p), 0 < p < 1."""
    return (math.lgamma(m + 1) - math.lgamma(k + 1) - math.lgamma(m - k + 1)
            + k * math.log(p) + (m - k) * math.log1p(-p))  # fmt: skip


def band(m, p, level):
    """(lo, hi): the largest central band outside which each tail holds at most level / 2."""
    if not (isinstance(m, int) and m > 0 and 0.0 < p < 1.0 and 0.0 < level < 1.0):
        raise ValueError(
            f"a band needs m > 0 lanes, 0 < p < 1 and 0 < level < 1: {m}, {p}, {level}"
        )
    half = level / 2.0
    lo, tail = 0, 0.0
    while lo <= m and tail + math.exp(log_pmf(m, p, lo)) <= half:
        tail += math.exp(log_pmf(m, p, lo))
        lo += 1
    hi, tail = m, 0.0
    while hi >= 0 and tail + math.exp(log_pmf(m, p, hi)) <= half:
        tail += math.exp(log_pmf(m, p, hi))
        hi -= 1
    return lo, hi


def outside(m, p, lo, hi):
    """P(X < lo or X > hi) for X ~ Binomial(m, p): a plant's chance of landing outside a band."""
    return math.fsum(math.exp(log_pmf(m, p, k)) for k in (*range(lo), *range(hi + 1, m + 1)))
