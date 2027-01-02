"""FR-67. Split one passive withdrawal between mixed receivers.

Every chamber starts with 1 amol. Use prescribed flows and a one-second
step. Test the liquid guard on the actual layer packets, then score every
owner against the physical transfer at the exact input concentration.
"""

import json
import math
from fractions import Fraction as F

from tube_drain import close

from cells.models.tube_network import Edge, Network
from cells.models.tube_transport import Pool, carry

POOLS = tuple(Pool(i, "mixed", "X") for i in range(3))
LAYERS = (("core", F(3, 4)), ("rim", F(1, 4)))
ENCODINGS = ("forward", "reverse", "permuted")


def layouts(q, boundary):
    # A three-edge case holds both receivers' total inflows fixed. Only
    # the allocation between the two parallel edges to receiver 2 changes.
    if not boundary:
        yield "single", (q, 0.0)
        yield "halves", (q / 2, q / 2)
        yield "unequal", (1.0, q - 1)
        yield "swapped", (q - 1, 1.0)
    for name, b in zip(
        ("parallel_a", "parallel_b"), (0.125, 0.25) if boundary else (0.375, 0.625), strict=True
    ):
        yield name, (0.375, b, q - (0.375 + b))


def direct(v, change):
    """Independent settlement for this 1 amol fixture and exact net flow.

    Avoid subtracting a rounded near-unit mass from one. On receipt
    include the division remainder before rounding the new stock.
    Store the amount tail as a numerator in units of 1/v amol.
    """
    flow = float(change)
    if F(flow) != change:
        raise ArithmeticError("control requires an exactly representable net flow")
    volume = v + flow
    if flow < 0:
        amount = volume / v
    else:
        added = flow / v
        amount = math.fsum((1.0, added, math.fma(-added, v, flow) / v))
    liquid_tail = math.fsum((v, flow, -volume))
    product = amount * v
    numerator = math.fsum((v, flow, -product, math.fma(-amount, v, product)))
    return volume, amount, liquid_tail, numerator


def check_control(v, changes):
    """Check nearest words and both local balances before summing."""
    rows = []
    for change in changes:
        w, x, dv, num = direct(v, change)
        liquid = F(v) + change
        stock = liquid / F(v)
        tail = F(num) / F(v)
        if not (
            w == float(liquid)
            and x == float(stock)
            and close(x / w, 1 / v)
            and F(w) + F(dv) == liquid
            and F(x) + tail == stock
        ):
            raise ArithmeticError("control lost an endpoint or its local rounding balance")
        rows.append(dict(volume_pL=w, amount_amol=x, volume_tail_pL=dv, amount_tail_amol=str(tail)))
    return rows


def bound_check(v, exact, liquid, packets, x, w, c):
    """Check default_readout on this row. Reconstruct the liquid shares
    from their specified rounding because carry only exposes solute packets.
    """
    u = F(1, 2**53)
    v, x, w, c = map(F, (v, x, w, c))
    if sum(map(F, liquid)) > F(0.90) * v:
        return None
    terms = dict(
        liquid=all(abs(F(a) - q) <= 3 * u * q for a, q in zip(liquid, exact, strict=True)),
        solute=all(abs(F(p) * v - q) <= 5 * u * q for p, q in zip(packets, exact, strict=True)),
        stock=abs(x - (1 - sum(map(F, packets)))) <= 2 * u,
        volume=abs(w - (v - sum(exact))) <= 5 * u * v,
        division=abs(c * w - x) <= u * abs(x),
    )
    return dict(budgets=terms, within_bound=w > 0 and abs(c * v - 1) <= F(13, 10**15))


def trial(mode, v, q, name, flows, encoding, *, advance=carry):
    dest = (1,) + (2,) * (len(flows) - 1)
    if sum(map(F, flows)) != F(q) or min(flows) < 0:
        raise ArithmeticError("invalid partition")
    changes = [-F(q), F(flows[0]), F(q) - F(flows[0])]
    if len(flows) == 3 and changes[1] != F(3, 8):
        raise ArithmeticError("changed first receiver")
    indices = list(range(len(flows)))
    if encoding == "permuted":
        indices.reverse()
    sign = -1 if encoding == "reverse" else 1
    edges = tuple(Edge(0, dest[j], 1.0) if sign == 1 else Edge(dest[j], 0, 1.0) for j in indices)
    cap = {"cap": 1.0} if mode == "full" else {}
    f = F(cap.get("cap", 0.90))
    # Reproduce only the specified packet rounding for the admission test.
    # Physical reference amounts below use the unrounded shares and ratio.
    exact = [F(rate) * weight for rate in flows for _, weight in LAYERS]
    liquid = list(map(float, exact))
    gross = sum(map(F, liquid))
    rounded = [float(F(u) * F(1 / v)) for u in liquid]
    debit = sum(map(F, rounded))
    allowed = gross <= f * F(v) and debit <= f
    reason = (
        "outgoing liquid and exchange exceed reserve"
        if gross > f * F(v)
        else "gross debit exceeds reserve"
    )
    row = dict(
        mode=mode,
        layout=name,
        encoding=encoding,
        initial_pL=v,
        total_pL=q,
        flows_pL_s=flows,
        receivers=dest,
        cap=float(f),
        allowed=allowed,
        unsplit_allowed=F(q) <= f * F(v),
        excess_pL=str(gross - f * F(v)),
    )
    old = dict.fromkeys(POOLS, 1.0)
    try:
        out = advance(
            Network(3, edges),
            1.0,
            volume=(v,) * 3,
            layered=(False,) * 3,
            species=("X",),
            amount=old,
            discharge=tuple(sign * flows[j] for j in indices),
            source=(0.0,) * 3,
            **cap,
        )
    except ValueError as exc:
        return dict(
            row,
            refusal=str(exc),
            passed=not allowed and str(exc) == reason and old == dict.fromkeys(POOLS, 1.0),
        )

    # Restore the original path order and orient each packet out of the donor.
    packets = [
        sign * out.faces[indices.index(j), layer, "X"]
        for j in range(len(flows))
        for layer, _ in LAYERS
    ]
    by_edge = [F(a) + F(b) for a, b in zip(packets[::2], packets[1::2], strict=True)]
    sent = sum(by_edge)
    from_faces = [1 - sent, 1 + by_edge[0], 1 + sum(by_edge[1:])]
    amounts = [out.amount[p] for p in POOLS]
    readings = [out.concentration[p] for p in POOLS]
    targets = [F(v) + delta for delta in changes]
    tails = [target - F(x) for target, x in zip(from_faces, amounts, strict=True)]
    water = [target - F(w) for target, w in zip(targets, out.volume, strict=True)]

    bound = bound_check(v, exact, liquid, packets, amounts[0], out.volume[0], readings[0])
    checks = dict(
        allowed=allowed,
        reserve_bound=(
            mode == "full"
            if bound is None
            else all(bound["budgets"].values()) and bound["within_bound"]
        ),
        input_unchanged=old == dict.fromkeys(POOLS, 1.0),
        empty_accounts=not out.radial
        and all(
            account == dict.fromkeys(POOLS, 0.0)
            for account in (out.supplied, out.removed, out.converted)
        ),
        peak=close(out.max_debit, F(q) / F(v)),
        faces=len(out.faces) == len(exact)
        and all(close(x, u / F(v)) for x, u in zip(packets, exact, strict=True)),
        settlement=amounts == list(map(float, from_faces)),
        current_volume=all(
            out.concentration[p] == out.amount[p] / out.volume[p.node] for p in POOLS
        ),
        volume=all(close(w, u) for w, u in zip(out.volume, targets, strict=True)),
        donor=close(amounts[0], targets[0] / F(v)) and close(readings[0], 1 / v),
        receivers=all(
            close(amounts[i], targets[i] / F(v)) and close(readings[i], 1 / v) for i in (1, 2)
        ),
    )
    return dict(
        row,
        checks=checks,
        passed=all(checks.values()),
        volume_pL=out.volume,
        amount_amol=amounts,
        concentration_uM=readings,
        max_debit=out.max_debit,
        packets_amol=packets,
        matches_packet_rounding=packets == rounded,
        default_bound=bound,
        packet_error_amol=str(sent - F(q) / F(v)),
        amount_tail_amol=list(map(str, tails)),
        volume_tail_pL=list(map(str, water)),
        amount_balance_amol=str(sum(tails)),
        volume_balance_pL=str(sum(water)),
        control=check_control(v, changes),
    )


def trials(*, advance=carry):
    almost = math.nextafter(3.0, 0.0)
    cases = (
        ("ordinary", 3.0, 2.625),
        ("guard", 3.0, almost),
        ("full", 3.0, almost),
        ("below", 1.0, math.nextafter(0.9, 0.0)),
        ("tie", 1.0, 0.9),
        ("above", 1.0, math.nextafter(0.9, 1.0)),
    )
    for mode, v, q in cases:
        for name, flows in layouts(q, v == 1):
            variants = [trial(mode, v, q, name, flows, how, advance=advance) for how in ENCODINGS]
            same = all(dict(r, encoding="forward") == variants[0] for r in variants)
            for r in variants:
                yield dict(r, same_encodings=same, passed=r["passed"] and same)


def main():
    rows = list(trials())
    summary = {}
    for mode in dict.fromkeys(r["mode"] for r in rows):
        group = [r for r in rows if r["mode"] == mode]
        summary[mode] = dict(
            passed=sum(r["passed"] for r in group),
            total=len(group),
            refused=sum("refusal" in r for r in group),
        )
    passed = sum(r["passed"] for r in rows)
    print(
        json.dumps(
            dict(passed=passed, total=len(rows), summary=summary, rows=rows),
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
