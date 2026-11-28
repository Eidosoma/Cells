"""Judged entries and the class rules of CRITERIA.md §3, as amendments 1 to 6 govern them.

An entry's outcome is one of:
- ``pass`` and ``fail``;
- ``inconclusive``, with ``by_order`` true where an order left its window (or amendment 5's V7 applies),
  which is what owes the retry (amendment 5, V3);
- ``not formed``: a refused readout, a missing run or a refused reference: inconclusive, never a pass;
- ``reported``: formed and not judged (an order with no resolved pair, CRITERIA §3.4).
"""

import re
from decimal import Decimal

from . import num
from .num import dec, ZERO, ONE, TWO

PASS, FAIL, INCONCLUSIVE, NOT_FORMED, REPORTED = "pass", "fail", "inconclusive", "not formed", "reported"
ORDER_LOW_OFFSET = Decimal("0.5")   # CRITERIA §3.5: the window [p − ½, 2.5]
ORDER_HIGH = Decimal("2.5")
L_WINDOW = (Decimal("2.5"), Decimal("3.5"))  # CRITERIA §3.4: the local orders of T2 and T4
RESOLVE = Decimal(10)  # "exceed 10 e_round"


class Entry:
    def __init__(self, owner, readout, cls, time=None, reads=None, readings=()):
        self.owner = owner
        self.readout = readout
        self.cls = cls
        self.time = time
        self.reads = sorted(set(reads or [owner]))
        self.outcome = None
        self.by_order = False
        self.statistic = None
        self.tolerance = None
        self.q = None
        self.factor = None
        self.cause = None
        self.detail = {}
        self.superseded = False
        self.set_aside = False   # amendment 7, item 11: recorded and not judged, on a confirmed citation of a miss
        self.steps = None
        self.readings = list(readings)

    @property
    def excluded(self):
        """Not counted toward a verdict: superseded by the retry (V7), or set aside at phase 2 (V4, item 11)."""
        return self.superseded or self.set_aside

    def done(self, outcome, cause=None):
        self.outcome = outcome
        if cause:
            self.cause = cause
        return self

    def not_formed(self, cause):
        return self.done(NOT_FORMED, cause)

    def key(self):
        return (self.owner, self.readout, self.cls, "" if self.time is None else num.fmt(self.time, 17))

    def record(self):
        out = {"run": self.owner, "readout": self.readout, "class": self.cls,
               "time_s": None if self.time is None else num.fmt(self.time, 17),
               "statistic": num.fmt(self.statistic), "tolerance": num.fmt(self.tolerance),
               "ratio": num.fmt(num.ratio(self.statistic, self.tolerance)), "verdict": self.outcome,
               "reads": self.reads}
        if self.q is not None:
            out["q"] = [num.fmt(q, 8) for q in self.q] if isinstance(self.q, list) else num.fmt(self.q, 8)
        if self.factor is not None:
            out["factor"] = num.fmt(self.factor, 8)
        if self.by_order:
            out["by_order"] = True
        if self.cause:
            out["cause"] = self.cause
        if self.superseded:
            out["superseded_by_retry"] = True
        if self.set_aside:
            out["not_judged"] = "a bound the repeated rehearsal missed (V4; amendment 7, item 11)"
        if self.steps is not None:
            out["steps_s"] = [repr(s) for s in self.steps]
        if self.readings:
            out["readings"] = sorted(set(self.readings))
        for key, value in sorted(self.detail.items()):
            out[key] = num.fmt(value) if isinstance(value, Decimal) else value
        return out


# --- E ---------------------------------------------------------------------------------------------


def score_equal(entry, pairs):
    """Bit for bit, the sign of zero included (CRITERIA §3.1). ``pairs`` are (where, a, b) with b None where
    the value cannot be read; a difference anywhere fails, a missing value leaves the entry not formed."""
    differing, absent = [], []
    for where, a, b in pairs:
        if a is None or b is None:
            absent.append(where)
        elif not num.same_bits(a, b):
            differing.append(where)
    entry.statistic = Decimal(len(differing))
    entry.tolerance = ZERO
    if differing:
        entry.detail["first_difference"] = str(differing[0])
        return entry.done(FAIL, "%d values differ" % len(differing))  # nothing hides a fail (CRITERIA §4)
    if absent:
        return entry.not_formed("not formed at %s" % ", ".join(str(w) for w in absent[:4]))
    if not pairs:
        return entry.not_formed("nothing to compare (amendment 4, item 1: nothing passes empty)")
    return entry.done(PASS)


def score_plus_zero(entry, value, cause=None):
    if value is None:
        return entry.not_formed(cause or "the value is not formed")
    entry.statistic = ZERO if num.is_plus_zero(value) else ONE
    entry.tolerance = ZERO
    if not num.is_plus_zero(value):
        entry.detail["value"] = repr(value)
        return entry.done(FAIL, "not +0.0 bit for bit")
    return entry.done(PASS)


# --- R and B ----------------------------------------------------------------------------------------


def score_within(entry, run_value, expected, tolerance):
    """|run − expected| ≤ tolerance, exactly (classes R and B, CRITERIA §3.2 and §3.3)."""
    if run_value is None or expected is None or tolerance is None:
        return entry.not_formed(entry.cause or "not formed")
    statistic = num.absd(num.sub(dec(run_value), expected))
    entry.statistic, entry.tolerance = statistic, tolerance
    return entry.done(PASS if statistic <= tolerance else FAIL)


# --- S, with amendment 5's V7 -------------------------------------------------------------------------


def window(p):
    return (num.sub(Decimal(p), ORDER_LOW_OFFSET), ORDER_HIGH)


def score_stepped(entry, p, coarse, middle, fine, reference, accuracy, e_round):
    """CRITERIA §3.5 with V7. ``coarse``, ``middle``, ``fine`` and ``reference`` map each compared time to a
    value (Decimal) or None. Returns the entry, its τ and est in ``detail``.

    | Differences above 10 e_round | error ≤ τ             | error > τ             |
    | neither                      | pass                  | fail                  |
    | exactly one                  | inconclusive by order | fail                  |
    | both, order in the window    | pass                  | fail                  |
    | both, order outside          | inconclusive by order | inconclusive by order |
    """
    times = sorted(reference)
    absent = [t for t in times if any(series.get(t) is None for series in (coarse, middle, fine, reference))]
    if absent or not times:
        return entry.not_formed("not formed at %s" % [num.fmt(t, 8) for t in absent[:4]] if absent else
                                "no compared time")
    d2 = max(num.absd(num.sub(middle[t], coarse[t])) for t in times)
    d1 = max(num.absd(num.sub(fine[t], middle[t])) for t in times)
    error = max(num.absd(num.sub(fine[t], reference[t])) for t in times)
    two_p = num.pow2(p)
    est = max(num.div(d1, num.sub(two_p, ONE)), num.div(d2, num.mul(two_p, num.sub(two_p, ONE))))
    tau = num.add(num.mul(Decimal(3), est), accuracy, e_round)
    threshold = num.mul(RESOLVE, e_round)
    entry.statistic, entry.tolerance = error, tau
    entry.detail.update({"d1": d1, "d2": d2, "est": est, "e_round": e_round, "p": p})
    resolved = (d1 > threshold, d2 > threshold)
    if all(resolved):
        q = num.log2(num.div(d2, d1))
        entry.q = q
        low, high = window(p)
        # amendment 5, D1: 3 est is 3 max(1, 2^(q−p)) (2^q − 1)/(2^p − 1) times the error at the finest step
        entry.factor = num.mul(Decimal(3), max(ONE, num.CTX.power(TWO, num.sub(q, Decimal(p)))),
                               num.div(num.sub(num.CTX.power(TWO, q), ONE), num.sub(two_p, ONE)))
        if low <= q <= high:
            return entry.done(PASS if error <= tau else FAIL)
        entry.by_order = True
        return entry.done(INCONCLUSIVE, "the resolved order %s is outside [%s, %s]" % (num.fmt(q, 6), low, high))
    if not any(resolved):
        entry.detail["order"] = "unresolved: both differences at most 10 e_round"
        return entry.done(PASS if error <= tau else FAIL)
    entry.detail["order"] = "exactly one difference at most 10 e_round (amendment 5, V7)"
    if error <= tau:
        entry.by_order = True
        return entry.done(INCONCLUSIVE, "exactly one difference is at rounding (V7)")
    return entry.done(FAIL)


# --- L: the local orders of T2 and T4 (CRITERIA §3.4) ------------------------------------------------------


def score_local_orders(entry, errors, e_rounds):
    """``errors`` e_j on the ladder's steps, coarsest first. A pair is resolved where both exceed 10 e_round; a
    resolved q_j outside [2.5, 3.5] makes the entry inconclusive by order. A pair with both errors at rounding is
    reported; one with exactly one at rounding is inconclusive by order while ``L_PAIRS_TAKE_V7`` (reading J10)."""
    if any(e is None for e in errors) or len(errors) < 2:
        return entry.not_formed("an error of the ladder is not formed")
    from .readings import L_PAIRS_TAKE_V7
    qs, outside, unresolved, one_sided = [], [], 0, 0
    for j in range(len(errors) - 1):
        a, b = errors[j], errors[j + 1]
        above = (a > num.mul(RESOLVE, e_rounds[j]), b > num.mul(RESOLVE, e_rounds[j + 1]))
        if all(above) and b > 0:
            q = num.log2(num.div(a, b))
            qs.append(q)
            if not (L_WINDOW[0] <= q <= L_WINDOW[1]):
                outside.append(q)
        else:
            qs.append(None)
            unresolved += 1
            if any(above):
                one_sided += 1
    entry.q = [q for q in qs]
    entry.statistic = None
    entry.detail["pairs_unresolved"] = unresolved
    entry.detail["errors"] = [num.fmt(e) for e in errors]
    if outside:
        entry.by_order = True
        return entry.done(INCONCLUSIVE, "a resolved local order is outside [2.5, 3.5]")
    if one_sided and L_PAIRS_TAKE_V7:
        entry.by_order = True
        entry.readings.append("J10")
        return entry.done(INCONCLUSIVE, "a pair with exactly one error at rounding (V7 read into §3.4, reading J10)")
    if unresolved == len(qs):
        return entry.done(REPORTED, "no pair is resolved: reported, not judged (CRITERIA §3.4)")
    return entry.done(PASS)


# --- N and U (CRITERIA §3.6) -----------------------------------------------------------------------------


def score_never_falls(entry, rows):
    """``rows``: every (time, value) of the series. It never falls between rows and is never negative."""
    if rows is None:
        return entry.not_formed("the series is not formed")
    bad = [t for t, v in rows if v is None or v != v or v in (float("inf"), float("-inf"))]
    if bad:
        return entry.not_formed("a value is missing or not finite (D5)")
    falls = [(t1, t2) for (t1, v1), (t2, v2) in zip(rows, rows[1:]) if v2 < v1]
    negative = [t for t, v in rows if v < 0]
    entry.statistic = Decimal(len(falls) + len(negative))
    entry.tolerance = ZERO
    if falls or negative:
        entry.detail["first"] = repr(falls[0] if falls else negative[0])
        return entry.done(FAIL, "falls between rows or is negative")
    return entry.done(PASS)


# --- M1 and M2 (CRITERIA §3.7, amendment 5 V6 and C4) ------------------------------------------------------

NUMBER = r"([+-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"


def m1_parse(message, ledgers, need_energy=False):
    """V6: ``<ledger> ledger: residual <num> <unit>, tolerance <num> <unit>``, anywhere in the message.

    Returns (holds, occurrences, cause); an occurrence is (ledger, residual text, tolerance text)."""
    if not isinstance(message, str):
        return False, [], "no message"
    occurrences, cause = [], None
    for ledger, unit in sorted(ledgers.items()):
        opener = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(ledger) + r" ledger: ")
        rest = re.compile(r"residual " + NUMBER + " " + re.escape(unit) + r", tolerance " + NUMBER + " "
                          + re.escape(unit) + r"(?![A-Za-z0-9_])")
        for match in opener.finditer(message):
            tail = rest.match(message, match.end())
            if tail is None:
                cause = cause or "%r ledger: is not followed by V6's format" % ledger
                continue
            residual, tolerance = dec(tail.group(1)), dec(tail.group(2))
            if not (num.absd(residual) > tolerance > 0):
                cause = cause or "%r ledger: not |residual| > tolerance > 0" % ledger
                continue
            occurrences.append((ledger, tail.group(1), tail.group(2)))
    if cause:
        return False, occurrences, cause
    if not occurrences:
        return False, occurrences, "no ledger of the strings note in V6's format"
    if need_energy and not any(o[0] == "energy" for o in occurrences):
        return False, occurrences, "no occurrence of the energy ledger (V6)"
    return True, occurrences, None


def half_last_digit(text):
    """Half a unit in the last printed digit of a number's text (CRITERIA §3.7, M2)."""
    exponent = dec(text).as_tuple().exponent
    return num.mul(Decimal("0.5"), num.CTX.power(Decimal(10), exponent))


def m2_holds(entry, occurrences, h_missing, e_round):
    energy = [o for o in occurrences if o[0] == "energy"]
    if not energy or h_missing is None:
        return entry.not_formed("M2 is not formed: no energy occurrence or no H_missing")
    worst = None
    for _ledger, residual_text, tolerance_text in energy:
        statistic = num.absd(num.sub(num.absd(dec(residual_text)), h_missing))
        tolerance = num.add(dec(tolerance_text), half_last_digit(residual_text), e_round)
        if worst is None or num.ratio(statistic, tolerance) > num.ratio(*worst):
            worst = (statistic, tolerance)
    entry.statistic, entry.tolerance = worst
    entry.detail["H_missing"] = h_missing
    return entry.done(PASS if worst[0] <= worst[1] else FAIL)


def strip_digits(message):
    """P18: the message with its digits removed."""
    return re.sub(r"[0-9]", "", message) if isinstance(message, str) else message
