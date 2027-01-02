"""FR-67 mixed withdrawals with rounded initial ratios or time products.

The analytic target uses the binary64 inputs as exact rationals. The
alternative settlement is a control for this one uniform stage only.
"""

import json
import math
from fractions import Fraction
from itertools import product

from cells.models.tube_network import Edge, Network
from cells.models.tube_transport import Pool, carry


def close(actual, target):
    # Relative even at a near-empty endpoint. An absolute floor can hide a lost stock.
    return math.isclose(actual, float(target), rel_tol=2e-13, abs_tol=0.0)


def complement(total, left, target):
    """Compare each high word to the independently rounded rational endpoint.

    Keep a signed balance separately. Neither high word includes that balance.
    """
    right = total - left
    tail = math.fsum((total, -left, -right))
    if left != float(target) or right != float(Fraction(total) - target):
        raise ArithmeticError("incorrect control endpoint")
    if Fraction(left) + Fraction(right) + Fraction(tail) != total:
        raise ArithmeticError("lost control balance")
    return right, tail


def trial(path, h, stock, mode, *, advance=carry):
    port = path == "port"
    n = 1 if port else 2
    net = Network(n, () if port else (Edge(0, 1, 1.0),))
    pools = tuple(Pool(i, "mixed", "X") for i in range(n))
    donor = pools[-1] if path == "reverse" else pools[0]
    q = 2.625 / h if mode == "ordinary" else math.nextafter(3.0 / h, 0.0)
    moved = Fraction(h) * Fraction(q)
    left = 3 - moved
    c = Fraction(stock) / 3
    expected = c * left
    cap = {} if mode != "full" else {"cap": 1.0}
    allow = moved <= 3 * Fraction(cap.get("cap", 0.9))
    old = dict.fromkeys(pools, stock)
    sign = -1 if path == "reverse" else 1
    row = dict(
        path=path,
        mode=mode,
        cap=cap.get("cap", 0.9),
        dt_s=h,
        rate_pL_s=q,
        stock_amol=stock,
        reference_uM=float(c),
        remaining_pL=float(left),
        remaining_amol=float(expected),
        expect_accept=allow,
    )
    try:
        out = advance(
            net,
            h,
            volume=(3.0,) * n,
            layered=(False,) * n,
            species=("X",),
            amount=old,
            discharge=() if port else (sign * q,),
            source=(-q,) if port else (0.0, 0.0),
            **cap,
        )
    except ValueError as exc:
        reason = str(exc)
        return dict(
            row,
            refusal=reason,
            passed=not allow
            and reason == "outgoing liquid and exchange exceed reserve"
            and old == dict.fromkeys(pools, stock),
        )

    if old != dict.fromkeys(pools, stock):
        raise ArithmeticError("mutated initial amounts")
    x, w = out.amount[donor], out.volume[donor.node]
    amounts = [x]
    volumes = [w]
    if port:
        amounts.append(out.removed[donor])
        packets = [out.removed[donor]]
        targets = [c * moved]
    else:
        receiver = pools[1 - donor.node]
        amounts.append(out.amount[receiver])
        volumes.append(out.volume[receiver.node])
        packets = [sign * out.faces[0, layer, "X"] for layer in ("core", "rim")]
        targets = [c * moved * f for f in (Fraction(3, 4), Fraction(1, 4))]
    packets_ok = close(out.max_debit, moved / 3) and all(
        close(p, goal) for p, goal in zip(packets, targets, strict=True)
    )

    other = {
        "supply_amol": [out.supplied[p] for p in pools],
        "conversion_amol": [out.converted[p] for p in pools],
        "other_removal_amol": [out.removed[p] for p in pools if not port],
    }
    unused_zero = all(x == 0 for values in other.values() for x in values)
    # Displaying one rounded number per face may omit low parts. Distinguish
    # exact replay of the displayed transfers from the accuracy test.
    sent = sum(map(Fraction, packets))
    displayed = [float(Fraction(stock) - sent), float((n - 1) * Fraction(stock) + sent)]

    # The two partial controls isolate a rounded old concentration and a
    # rounded remaining volume. In each calculation everything else is exact.
    quotient_only = (Fraction(stock) - Fraction(float(c)) * moved) / left
    volume_only = expected / Fraction(w)
    # For these inputs one FMA recovers the retained volume exactly. Form
    # the small stock directly. Check both ends, including the external debit.
    v = math.fma(-h, q, 3.0)
    a = (stock * v) / 3.0
    b, da = complement(n * stock, a, expected)
    u, dv = complement(n * 3.0, v, left)
    if Fraction(v) != left or not (close(a / v, c) and close(b / u, c)):
        raise ArithmeticError("control lost uniformity")
    readout = all(out.concentration[p] == out.amount[p] / out.volume[p.node] for p in pools)
    uniform = all(close(out.concentration[p], c) for p in pools)
    stock_ok = close(x, expected) and close(amounts[1], n * Fraction(stock) - expected)
    volume_ok = close(w, left) and (port or close(volumes[1], 6 - left))
    return dict(
        row,
        amount_amol=amounts,
        volume_pL=volumes,
        donor_uM=out.concentration[donor],
        receiver_uM=None if port else out.concentration[receiver],
        max_debit=out.max_debit,
        amount_balance_amol=str(n * Fraction(stock) - sum(map(Fraction, amounts))),
        packets_amol=packets,
        packets_ok=packets_ok,
        matches_displayed=amounts == displayed,
        packets_nearest=packets == list(map(float, targets)),
        unused_amol=other,
        unused_zero=unused_zero,
        readout_consistent=readout,
        uniform=uniform,
        stock_ok=stock_ok,
        volume_ok=volume_ok,
        quotient_only_uM=float(quotient_only),
        volume_only_uM=float(volume_only),
        control_amount_amol=[a, b],
        control_volume_pL=[v, u],
        control_uM=[a / v, b / u],
        control_balance_amol=da,
        control_balance_pL=dv,
        passed=allow
        and unused_zero
        and packets_ok
        and readout
        and uniform
        and stock_ok
        and volume_ok,
    )


def trials(*, advance=carry):
    return [
        trial(*case, advance=advance)
        for case in product(
            ("forward", "reverse", "port"),
            (1.0, 3.0),
            (1.0, 3.0, 5.0),
            ("ordinary", "guard", "full"),
        )
    ]


def main():
    rows = trials()
    passed = sum(row["passed"] for row in rows)
    print(json.dumps(dict(passed=passed, total=len(rows), rows=rows), indent=2, allow_nan=False))
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
