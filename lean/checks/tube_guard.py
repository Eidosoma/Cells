"""FR-67 concentration decisions before one mixed, passive withdrawal.

Use the existing host fixtures in both settlement modes. Predict from inputs
alone, then call carry unchanged. A correct prediction of a bad concentration
passes this diagnostic. The original accuracy checks still report the miss.
"""

import json
import math
import struct
from collections import Counter
from fractions import Fraction as F

import tube_drain
import tube_network
import tube_outlets

from cells.models.tube_network import Edge, Network
from cells.models.tube_transport import Pool, carry

U = F(1, 2**53)
KEEP = 1 - F(2e-13)


def rn(x):
    """Round once to binary64, then use the represented value exactly."""
    return F(float(x))


def observed(r, c):
    """The existing test and the theorem must agree on the reported words."""
    passed = tube_drain.close(r, c)
    if passed != (abs(F(r) - c) <= (1 - KEEP) * max(F(r), c)):
        raise ArithmeticError("rounded tolerance product changes verdict")
    return "inside" if passed else "high" if r > c else "low"


def band(c):
    """Adjacent words bracketing both cuts for |r-c| ≤ τ max(r,c)."""
    lo, hi = float(KEEP * c), float(c / KEEP)
    if F(lo) < KEEP * c:
        lo = math.nextafter(lo, math.inf)
    if KEEP * F(hi) > c:
        hi = math.nextafter(hi, -math.inf)
    prev = math.nextafter(lo, -math.inf)
    following = math.nextafter(hi, math.inf)
    if not (F(prev) < KEEP * c <= F(lo) and KEEP * F(hi) <= c < KEEP * F(following)):
        raise ArithmeticError("invalid tolerance band")
    return (prev, lo), (hi, following)


def crosses(x, w, pair):
    """Compare amounts in amol. An exact midpoint goes to the even word."""
    a, b = pair
    threshold = (F(a) + F(b)) * w
    even = struct.pack(">d", b)[-1] & 1 == 0
    return 2 * x > threshold or (2 * x == threshold and even)


def predict(m, w, c, exact):
    """Proposed remainder m is initial stock minus all individual packets."""
    alpha = 0 if exact else U
    error = (alpha + U + alpha * U) * m
    low, high = m - error, m + error
    goal = c * w
    if high < KEEP * goal:
        enclosure = "low"
    elif KEEP * low > goal:
        enclosure = "high"
    elif KEEP * goal <= low and KEEP * high <= goal:
        enclosure = "inside"
    else:
        enclosure = "unresolved"
    # Run the sharp test even on conclusive intervals as a cross-check.
    x = m if exact else rn(m)
    lower, upper = band(c)
    if not crosses(x, w, lower):
        verdict = "low"
    elif crosses(x, w, upper):
        verdict = "high"
    else:
        verdict = "inside"
    return x, enclosure, verdict


def proposal(net, dt, *, volume, layered, species, amount, discharge, source, cap=0.90):
    """Reconstruct the rounded proposal from specified binary64 operations.

    Only a single mixed donor and pure outflow are allowed. In particular,
    a port also sends two packets even though its receipt is aggregated.
    """
    outgoing = [(i, -q) for i, q in enumerate(source) if q < 0]
    outgoing.extend(
        (edge.tail if q > 0 else edge.head, abs(q))
        for edge, q in zip(net.edges, discharge, strict=True)
        if q
    )
    if len({i for i, _ in outgoing}) != 1 or max(source) > 0 or any(layered) or len(species) != 1:
        raise ValueError("expected one passive mixed donor")
    donor = Pool(outgoing[0][0], "mixed", species[0])
    v, a = F(volume[donor.node]), F(amount[donor])
    c = rn(a / v)
    rate = sum(F(q) for _, q in outgoing)
    w = rn(v - rn(F(dt) * rn(rate)))
    times = (rn(F(dt) * F(3, 4)), rn(F(dt) * F(1, 4)))
    liquid = [rn(t * F(q)) for _, q in outgoing for t in times]
    debit = sum(rn(vq * c) for vq in liquid)
    reason = None
    if w <= 0:
        reason = "depleted volume"
    elif sum(liquid) > F(cap) * v:
        reason = "outgoing liquid and exchange exceed reserve"
    elif debit > F(cap) * a:
        reason = "gross debit exceeds reserve"
    return donor, a - debit, w, c, reason, v - F(dt) * rate


def compare(net, dt, options):
    donor, m, w, c, reason, ideal_volume = proposal(net, dt, **options)
    forecasts = {
        mode: predict(m, w, c, mode == "exact") if reason is None else (None, None, "reserve")
        for mode in ("default", "exact")
    }
    row = dict(
        volume_pL=float(w),
        proposed_amol=str(m),
        target_uM=float(c),
        refusal=reason,
        volume_close=tube_drain.close(float(w), ideal_volume),
        ideal_volume_pL=str(ideal_volume),
        initial_amol=str(options["amount"][donor]),
        initial_pL=options["volume"][donor.node],
        dt_s=dt,
        discharge_pL_s=options["discharge"],
        source_pL_s=options["source"],
        cap=options.get("cap", 0.90),
    )
    start = options["amount"].copy()
    for mode, (x, enclosure, verdict) in forecasts.items():
        exact = mode == "exact"
        try:
            out = carry(net, dt, **options, **({"exact_settlement": True} if exact else {}))
        except ValueError as exc:
            out = exc
            ok = str(exc) == reason
            actual = None
        else:
            actual = out.concentration[donor]
            ok = (
                reason is None
                and F(out.volume[donor.node]) == w
                and F(out.amount[donor]) == x
                and abs(x - m) <= (0 if exact else U) * m
                and abs(F(actual) * w - x) <= U * x
                and actual == float(x / w)
                and observed(actual, c) == verdict
                and enclosure in ("unresolved", verdict)
            )
        if not exact:
            original = out
        row[mode] = dict(
            enclosure=enclosure,
            prediction=verdict,
            actual_uM=actual,
            ok=ok and options["amount"] == start,
        )
    return row, original


def replay(name, trials):
    """Pass the unmodified default outcome back to each original reader."""
    rows = []

    def advance(net, dt, **options):
        row, out = compare(net, dt, options)
        rows.append(row)
        if isinstance(out, ValueError):
            raise out
        return out

    results = list(trials(advance=advance))
    for i, (result, row) in enumerate(zip(results, rows, strict=True)):
        row.update(suite=name, index=i, original_passed=result["passed"])
    return rows


def edges():
    """Around ¼ or ½ tick of packet error divided by the tolerance."""
    pool = Pool(0, "mixed", "X")
    net = Network(1, ())
    for ticks in (1_250_000_000_000, 2_500_000_000_000):
        for n in range(ticks - 4, ticks + 4):
            options = dict(
                volume=(1.0,),
                layered=(False,),
                species=("X",),
                amount={pool: 1.0},
                discharge=(),
                source=(n * 2.0**-53 - 1,),
                cap=1.0,
            )
            row, _ = compare(net, 1.0, options)
            yield dict(row, ticks=n)


def parallel():
    """The smaller rate vanishes from the net liquid rate but moves solute.

    In units of 2⁻⁵³ the lower tolerance boundary is between 1801 and
    1802 ticks below one. Aim at their midpoint and either side.
    """
    net = Network(2, (Edge(0, 1, 1.0), Edge(0, 1, 1.0)))
    for w in (F(3, 2**14), F(5, 2**15)):
        for side in (-1, 0, 1):
            small = w * F(3603, 2**54) + side * F(1, 2**70)
            options = dict(
                volume=(1.0, 1.0),
                layered=(False, False),
                species=("X",),
                amount={Pool(i, "mixed", "X"): 1.0 for i in range(2)},
                discharge=(float(1 - w), float(small)),
                source=(0.0, 0.0),
                cap=1.0,
            )
            row, _ = compare(net, 1.0, options)
            if row["volume_pL"] != w or F(row["proposed_amol"]) != w - small:
                raise ArithmeticError("parallel flow missed the boundary fixture")
            yield dict(row, side=side)


def controls():
    """Zero stock and a solute-only reserve refusal at the default cap."""
    for v, a, q in ((1.0, 0.0, 0.875), (3.0, 1.75, math.nextafter(2.7, 0.0))):
        options = dict(
            volume=(v,),
            layered=(False,),
            species=("X",),
            amount={Pool(0, "mixed", "X"): a},
            discharge=(),
            source=(-q,),
        )
        row, _ = compare(Network(1, ()), 1.0, options)
        yield row


def midpoints():
    """Use exact proposed stocks immediately to both sides and on each tie."""
    for c in map(F, (1.0, math.nextafter(1.0, math.inf), 1.5, math.nextafter(1.5, math.inf))):
        for edge, pair in zip(("lower", "upper"), band(c), strict=True):
            a, b = map(F, pair)
            for side in (-1, 0, 1):
                w = F(3)
                x = w * ((a + b) / 2 + side * (b - a) / 4)
                _, enclosure, prediction = predict(x, w, c, True)
                r = float(x / w)
                ok = observed(r, c) == prediction and enclosure in ("unresolved", prediction)
                yield dict(
                    target_uM=float(c),
                    edge=edge,
                    side=side,
                    enclosure=enclosure,
                    prediction=prediction,
                    rounded_uM=r,
                    ok=ok and crosses(x, w, pair) == (r == b),
                )


def main():
    cases = dict(
        conditioning=tube_network.conditioning,
        split=tube_network.split_packets,
        drain=tube_drain.trials,
        outlets=tube_outlets.trials,
    )
    rows = [row for name, caseset in cases.items() for row in replay(name, caseset)]
    groups = dict(
        existing=rows, boundary=list(edges()), parallel=list(parallel()), controls=list(controls())
    )
    ties = list(midpoints())
    summary = {
        group: {
            mode: dict(Counter(r[mode]["prediction"] for r in data))
            for mode in ("default", "exact")
        }
        for group, data in groups.items()
    }
    reports = [r[k] for data in groups.values() for r in data for k in ("default", "exact")] + ties
    passed = sum(r["ok"] for r in reports)
    print(
        json.dumps(
            dict(
                passed=passed,
                total=len(reports),
                summary=summary,
                **groups,
                midpoints=ties,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    return int(passed != len(reports))


if __name__ == "__main__":
    raise SystemExit(main())
