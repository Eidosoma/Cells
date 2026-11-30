"""M1's form, M1 and M2: a stop's message (CRITERIA.md section 3.6, TABLE.md section 5).

Readings:
- `<num>` is an optional sign, digits, an optional point *with* its fraction, and an optional exponent with e or
  E and an optional sign: "5." and ".5" are not numbers of the form (the text says "digits with an optional
  point and fraction"), so a clause printing either is not a complete occurrence.
- A unit ends the occurrence where it is followed by the message's end, white space or one of , ; . ) ] } |,
  so that "pJ" is not read inside "pJ/s".
"""

import re
from decimal import Decimal

from .dec import U, last_digit_unit

NUM = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
_GUARD = r"(?<![A-Za-z0-9_])"
_UNIT_END = r"(?=$|[\s,;.)\]}|])"


class Clause:
    def __init__(self, ledger, start, text):
        self.ledger = ledger
        self.start = start
        self.text = text
        self.complete = False
        self.residual_str = None
        self.tolerance_str = None
        self.residual = None
        self.tolerance = None

    def holds(self):
        """A complete occurrence whose numbers are both finite with |residual| > tolerance > 0."""
        return self.complete and abs(self.residual) > self.tolerance > 0

    def describe(self):
        return {"ledger": self.ledger, "complete": self.complete, "residual": self.residual_str,
                "tolerance": self.tolerance_str}


def clauses(message, ledger_units):
    """Every clause `<ledger> ledger:` of a note ledger, guarded, with what follows it to the next clause.
    ledger_units: {name: set of admitted units}."""
    if not isinstance(message, str):
        return []
    heads = []
    for name in ledger_units:
        for m in re.finditer(_GUARD + re.escape(name) + r" ledger:", message):
            heads.append((m.start(), name))
    heads.sort()
    out = []
    for i, (pos, name) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(message)
        c = Clause(name, pos, message[pos:end])
        for unit in sorted(ledger_units[name]):
            pat = (re.escape(name) + r" ledger: residual (" + NUM + r") " + re.escape(unit) + r", tolerance ("
                   + NUM + r") " + re.escape(unit) + _UNIT_END)
            m = re.match(pat, message[pos:])
            if m:
                c.complete = True
                c.residual_str, c.tolerance_str = m.group(1), m.group(2)
                c.residual, c.tolerance = Decimal(m.group(1)), Decimal(m.group(2))
                break
        out.append(c)
    return out


def meets_m1_form(message, ledger_units):
    """A message meets M1's form where it holds an occurrence of any note ledger, both numbers finite, with
    |residual| > tolerance > 0. That decides an honest run's stop, whatever its kind."""
    return any(c.holds() for c in clauses(message, ledger_units))


def names(message, ledger_units):
    return {c.ledger for c in clauses(message, ledger_units)}


def m1(message, ledger_units, row_ledgers):
    """M1 on a plant's stop path: at least one row clause, and every row clause a complete occurrence with
    |residual| > tolerance > 0. Returns (holds, row clauses)."""
    rows = [c for c in clauses(message, ledger_units) if c.ledger in row_ledgers]
    return (bool(rows) and all(c.holds() for c in rows)), rows


def m2_clause(clause, Rp, S_stop, sR, tauR):
    """M2 on one row clause: | |residual| - |R_p| | <= tolerance + half a unit in the residual's last printed
    digit + 32 (S_stop + 1) u s_R + tau_R. Returns (holds, distance, allowance)."""
    dist = abs(abs(clause.residual) - abs(Rp))
    allow = (clause.tolerance + last_digit_unit(clause.residual_str) / 2 + 32 * (S_stop + 1) * U * sR + tauR)
    return dist <= allow, dist, allow
