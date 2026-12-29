"""Check saved binding_reference.py --joint results without a root solver.

Only for its 1 mM binder, three negative targets and unit release weights.
Use exact fractions of the reported binary64 concentrations. The four trial
theorems in BindingReleaseBounds.lean separate necessary from sufficient
conditions. The solver's margin and the bisection comparison stay separate.
"""

import argparse
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

TOL = Fraction(1, 10**11)  # Same relative target as the direct root comparison.


def assess(targets, free):
    """Report exact ratios as fractions, including when the remainder is tiny."""
    h = tuple(map(Fraction, targets))
    room = 1 + sum(h)
    result = {"available_mM": str(room)}
    if room <= 0:
        return dict(result, verdict="correct_refusal" if free is None else "impossible_acceptance")
    if free is None:
        return dict(result, verdict="positive_refusal")
    y = tuple(map(Fraction, free))
    if min(y) <= 0:
        return dict(result, verdict="nonpositive_concentration")

    # Necessary. The base plus all free amounts must match the available
    # pool. The per-form base estimates must allow one common base amount.
    base = 1 / (1 + sum(1 / v for v in y))
    ratio = (base + sum(y)) / room
    forms = [v * (v - t) for v, t in zip(y, h, strict=True)]
    inventory_ok = abs(ratio - 1) <= TOL
    forms_ok = max(forms) * (1 - TOL) ** 2 <= min(forms) * (1 + TOL) ** 2

    # Sufficient. Combine the estimates with a separate estimate of the
    # base from the budget. A wide interval alone cannot reject the root.
    estimates = [*forms, room - sum(y)]
    lo, hi = min(estimates), max(estimates)
    bound = hi / lo - 1 if lo > 0 else None
    if not (inventory_ok and forms_ok):
        verdict = "contradicted"
    elif bound is not None and bound <= TOL:
        verdict = "certified"
    else:
        verdict = "unresolved"
    return dict(
        result,
        verdict=verdict,
        inventory_ratio=str(ratio),
        inventory_ok=inventory_ok,
        forms_ok=forms_ok,
        error_bound=str(bound) if bound is not None else None,
    )


def report(rows):
    """Require the whole two-backend fixture. Ignore all precomputed verdicts."""
    cases = {(-0.25,) * 3, (-0.375,) * 3}
    for t in (-1 / 16, -3 / 8, -7 / 16):
        boundary = -1 - 2 * t
        cases.update((t, t, math.nextafter(boundary, z)) for z in (-math.inf, boundary, math.inf))
    pending = {(name, h) for name in ("numpy", "jax_jit_cpu") for h in cases}
    checks = []
    for row in rows:
        name, h = row["backend"], tuple(row["totals_mM"])
        free = row["returned_free_mM"]
        if (name, h) not in pending or row["binder_mM"] != 1.0:
            raise ValueError("unexpected or repeated joint input")
        if row["valid"] is not (free is not None):
            raise ValueError("validity and returned concentrations disagree")
        if free is not None and (
            len(free) != 3 or not all(type(v) is float and math.isfinite(v) for v in free)
        ):
            raise ValueError("expected three finite binary64 concentrations")
        pending.remove((name, h))
        checks.append(dict(backend=name, totals_mM=h, **assess(h, free)))
    if pending:
        raise ValueError("missing joint inputs")
    counts = Counter(r["verdict"] for r in checks)
    complete = counts["certified"] + counts["correct_refusal"] == len(checks)
    return dict(relative_tolerance=str(TOL), counts=counts, complete=complete, rows=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joint", type=Path, help="JSON from binding_reference.py --joint")
    args = parser.parse_args()
    try:
        result = report(json.loads(args.joint.read_text())["rows"])
    except (KeyError, OSError, TypeError, ValueError) as err:
        parser.error(str(err))
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["complete"] else 1)
