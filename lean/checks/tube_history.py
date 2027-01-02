"""FR-67 passive histories. Check every prefix, including before reversal.

Concentrations are in µM, amounts in amol and volumes in pL. The common
clock and all liquid weights are dyadic. No reaction or clipping. Use
the withdrawal reader's relative tolerance, with no absolute floor.
"""

import argparse
import json
from fractions import Fraction as F
from math import ceil, fsum

from tube_drain import close

from cells.models.tube_network import Edge, Network
from cells.models.tube_transport import Pool, carry


def projection(row, values):
    return sum(w * x for w, x in zip(row, values, strict=True))


def settle_faces(hi, lo, packets):
    """Separate diagnostic on the same measured face amounts, with no feedback."""
    terms = (hi, lo, *packets)
    high = fsum(terms)
    low = fsum((*terms, -high))
    if F(high) + F(low) != sum(map(F, terms)):
        raise ArithmeticError("unresolved two-word control")
    return high, low


def check_turn(step, pools, moved, change):
    """Check both packet premises and the exact_history conclusion independently."""
    c = F(6004799503160661, 2**54)
    rate = (1 + c) / 4
    if (
        abs(moved) >= 2
        or F(step.faces[0, "core", "X"]) != change / 4
        or F(step.faces[0, "rim", "X"]) != change * c / 4
    ):
        return False
    for p, x in zip(pools, (-moved, moved), strict=True):
        expected = 1 + x * rate
        if (
            F(step.volume[p.node]) != 3 + x
            or step.amount[p] != expected
            or abs(expected / (3 + x) - c) >= F(1, 2**55)
            or F(step.concentration[p]) != c
        ):
            return False
    return sum(step.amount.values()) == 2


def replay(edges, pools, layered, volume, initial, h, stages, exact):
    net = Network(len(volume), tuple(Edge(i, j, 1.0) for i, j in edges))
    amount = dict(zip(pools, initial, strict=True))
    v = [F(volume[p.node]) / (2 if layered[p.node] else 1) for p in pools]
    ref = [F(x) / y for x, y in zip(initial, v, strict=True)]
    observed = list(map(float, ref))
    total = sum(map(F, initial))
    ticks = 2**64  # round local error bounds upward on a fixed µM grid
    bound = max(ceil(abs(F(c) - r) * ticks) for c, r in zip(observed, ref, strict=True))
    largest = peak_debit = max_drift = 0.0
    first = None
    passed = 0
    periods, shifts = [], set()
    prior = total
    control = [(x, 0.0) for x in initial]
    low_error, lattice = 0.0, 0
    moved, restarts, certified = F(0), 0, 0
    for n, (options, rows, supply, end_leg) in enumerate(stages, 1):
        old = amount
        if exact:
            options = dict(options, exact_settlement=True)
        step = carry(
            net, h, volume=volume, layered=layered, species=("X",), amount=amount, **options
        )
        volume, amount = step.volume, step.amount
        new = [F(volume[p.node]) / (2 if layered[p.node] else 1) for p in pools]
        actual = [step.concentration[p] for p in pools]
        # Each column consumes an old volume minus any external withdrawal.
        # Each row produces a new volume after adding the prescribed inlet.
        incoming, inlet_c = zip(*supply, strict=True)
        out = [u - sum(col) for u, col in zip(v, zip(*rows, strict=True), strict=True)]
        if min(min(out), min(incoming), min(map(min, rows))) < 0:
            raise ArithmeticError("negative weight")
        ports, updated, local = F(0), [], F(0)
        ok = True
        if exact:
            if any(type(x) is not F for x in amount.values()):
                raise ArithmeticError("missing exact stock")
            if len(pools) == 2:
                change = F(h) * F(options["discharge"][0])
                moved += change
                ok = check_turn(step, pools, moved, change)
                certified += int(ok)
        for i, p in enumerate(pools):
            row = rows[i]
            if sum(row) + incoming[i] != new[i]:
                raise ArithmeticError("liquid budget")
            credit = incoming[i] * inlet_c[i]
            loss = out[i] * ref[i]
            ports += credit - loss
            target = projection(row, ref) + credit
            updated.append(target / new[i])
            # Replay one ideal row at the OLD reported concentrations. The
            # gap to this step measures new error, excluding inherited error.
            here = (projection(row, map(F, observed)) + credit) / new[i]
            local = max(local, abs(F(actual[i]) - here))
            ok &= (
                close(step.supplied[p], credit)
                and close(step.removed[p], loss)
                and close(amount[p], target)
                and close(actual[i], updated[i])
            )
            largest = max(largest, float(abs(F(actual[i]) / updated[i] - 1)))
            if not ok and first is None:
                first = {
                    "step": n,
                    "pool": i,
                    "read": actual[i],
                    "goal": float(updated[i]),
                    "amount_ok": close(amount[p], target),
                    "concentration_ok": close(actual[i], updated[i]),
                }
        bound += ceil(local * ticks)
        if any(abs(F(c) - x) * ticks > bound for c, x in zip(actual, updated, strict=True)):
            raise ArithmeticError("prefix exceeds propagated local error")
        total += ports
        now = sum(map(F, amount.values()))
        if len(pools) == 2:
            shifts.add(float((now - prior) * 2**53))
            faces = tuple(step.faces.values())
            for i, sign in enumerate((-1, 1)):
                control[i] = settle_faces(*control[i], (sign * x for x in faces))
                low_error = max(low_error, abs(3 * (control[i][0] / volume[i]) - 1))
            # Test the nearest-grid hypotheses separately from the history verdict.
            # Only the forward leg has a donor at/below one and a receiver above.
            if options["discharge"][0] > 0:
                packet = sum(map(F, faces)) * 2**53
                sent = (F(old[pools[0]]) - F(amount[pools[0]])) * 2**53
                got = (F(amount[pools[1]]) - F(old[pools[1]])) * 2**52
                odd = 2 * (packet // 2) + 1
                if (
                    odd < packet < odd + F(1, 2)
                    and sent.denominator == got.denominator == 1
                    and abs(sent - packet) <= F(1, 2)
                    and abs(2 * got - packet) <= 1
                ):
                    if 2 * got - sent != 1:
                        raise ArithmeticError("unequal-grid conclusion")
                    lattice += 1
        peak_debit = max(peak_debit, step.max_debit)
        max_drift = max(max_drift, float(abs(now - total)))
        if end_leg:
            periods.append(
                {
                    "step": n,
                    "volume_pL": volume,
                    "concentration_uM": actual,
                    "drift_amol": float(now - total),
                    "bound_uM": bound / ticks,
                    "step_ticks": sorted(shifts),
                    "passed": ok,
                }
            )
            shifts.clear()
        prior, observed, ref, v = now, actual, updated, new
        passed += int(ok)
        if exact and n % 31 == 0:
            # Cross a serialization boundary without rounding the amounts.
            encoded = json.dumps(
                ([x.hex() for x in volume], [amount[p].as_integer_ratio() for p in pools])
            )
            saved_v, saved_x = json.loads(encoded)
            volume = tuple(map(float.fromhex, saved_v))
            amount = {p: F(*x) for p, x in zip(pools, saved_x, strict=True)}
            restarts += 1
    return {
        **(
            {"restarts": restarts, "certified_turn_steps": certified if len(pools) == 2 else None}
            if exact
            else {}
        ),
        "steps": n,
        "passed": passed,
        "first_miss": first,
        "turns": periods,
        "max_debit": peak_debit,
        "max_relative_concentration_error": largest,
        "max_abs_drift_amol": max_drift,
        "one_tick_forward_steps": lattice if len(pools) == 2 else None,
        "two_word_max_abs_3c_minus_1": low_error if len(pools) == 2 else None,
        "ok": passed == n,
    }


def round_trip(count, exact=False):
    """One eighth pL in each direction, at 1/8 pL/s for one second each."""

    def stages():
        q = F(1, 8 * count)
        left = right = F(3)
        for sign in (1, -1):
            for i in range(count):
                w = ((left - q, 0), (q, right)) if sign == 1 else ((left, q), (0, right - q))
                yield (
                    dict(discharge=(sign / 8,), source=(0.0, 0.0)),
                    w,
                    ((0, 0), (0, 0)),
                    i + 1 == count,
                )
                left, right = left - sign * q, right + sign * q

    return replay(
        ((0, 1),),
        (Pool(0, "mixed", "X"), Pool(1, "mixed", "X")),
        (False, False),
        (3.0, 3.0),
        (1.0, 1.0),
        1 / count,
        stages(),
        exact,
    )


def junction(exact=False):
    """Two simultaneous feeders, a layered middle and a reversing central port."""

    def stages():
        for sign in (1, -1) * 2:
            for i in range(4):
                # Old-to-new liquid table in 1/128 pL ticks. Row order is
                # left, core, rim, right. Reversal transposes this table.
                # Gross inward core/rim packets are 6/2 and 3/1, axial
                # diffusion 2 and 1 per layer, radial exchange 4, drift 2.
                c = 256 + 4 * (i if sign > 0 else 3 - i)
                table = ((244, 2, 2, 0), (8, c - 12, 4, 4), (4, 6, c - 8, 2), (0, 1, 1, 250))
                if sign < 0:
                    table = tuple(zip(*table, strict=True))
                w = tuple(tuple(F(x, 128) for x in row) for row in table)
                ports = (
                    ((8, 2), (0, 0), (0, 0), (4, 7))
                    if sign > 0
                    else ((0, 0), (3, 3), (1, 3), (0, 0))
                )
                supply = tuple((F(vol, 128), conc) for vol, conc in ports)
                options = dict(
                    discharge=(sign / 4, sign / 8),
                    source=(sign / 4, -sign / 8, sign / 8),
                    axial=(1 / 8, 1 / 16),
                    radial=(0.0, 1 / 8, 0.0),
                    inlet={(0, "X"): 2.0, (2, "X"): 7.0} if sign > 0 else {(1, "X"): 3.0},
                )
                yield options, w, supply, i == 3

    pools = (
        Pool(0, "mixed", "X"),
        Pool(1, "core", "X"),
        Pool(1, "rim", "X"),
        Pool(2, "mixed", "X"),
    )
    return replay(
        ((0, 1), (2, 1)),
        pools,
        (False, True, False),
        (2.0, 4.0, 2.0),
        (1.0, 3.0, 5.0, 9.0),
        0.25,
        stages(),
        exact,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact-settlement", action="store_true", help="carry exact packet sums")
    exact = parser.parse_args().exact_settlement
    cases = {
        "junction": junction(exact),
        **{str(n): round_trip(n, exact) for n in (1, 1024, 2048, 4096)},
    }
    print(json.dumps(cases, sort_keys=True, allow_nan=False))
    raise SystemExit(int(not all(row["ok"] for row in cases.values())))
