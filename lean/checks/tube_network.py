"""Independent FR-67 host comparisons. Run one section at a time.

Pressure is in Pa, time in s, volume in pL, work in fJ and amount in amol.
The boundary comparisons use the exact binary64 inputs, including the cap.
"""

import argparse
import json
import math
from fractions import Fraction
from itertools import combinations, pairwise, permutations, product
from pathlib import Path


def compare(case, actual, reference):
    """Ordinary cases have unit-scale inputs. Test each signed term separately."""
    return {
        "case": case,
        "actual": actual,
        "expected": reference,
        "passed": actual.keys() == reference.keys()
        and all(
            math.isclose(actual[k], v, rel_tol=2e-13, abs_tol=2e-14) for k, v in reference.items()
        ),
    }


def pressure():
    from cells.models.tube_network import Edge, Network, Wall

    # Diameter form, converting m³ to pL after computing SI resistance.
    for diameter in (50e-6, 100e-6):
        edge = Edge.tube(0, 1, radius_m=diameter / 2, length_m=0.2, viscosity_pa_s=1e-3)
        resistance = 128 * 1e-3 * 0.2 / (math.pi * diameter**4)
        g = 1e15 / resistance
        flow = Network(2, (edge,)).steady(pressure={0: -1.0, 1: 2.0})
        yield compare(
            f"diameter {diameter} m",
            dict(g=edge.conductance, q=flow.discharge[0], heat=flow.heat_rate),
            dict(g=g, q=-3 * g, heat=9 * g),
        )
    # Manufacture the pin from a chosen storage rate. Midpoint wall pressure
    # is 1 + u/4. The tube adds u/2. Reverse the edge without changing the wall.
    wall = Wall(12, 10, 2, drag=1 / 8, exterior=1 / 2, active=-1 / 4, rest_end=11)
    for u in (-1, 0, 1):
        for sign in (-1, 1):
            a, b = (0, 1) if sign == 1 else (1, 0)
            pin = 1 + 3 * u / 4
            step = Network(2, (Edge(a, b, 2),)).step(0.5, {1: wall}, pressure={0: pin})
            f = step.flow
            actual = dict(
                p=f.pressure[1],
                q=f.discharge[0],
                port=f.source[0],
                u=f.rate[1],
                volume=step.volume[1],
                boundary=step.boundary_work,
                rest=step.rest_work,
                active=step.active_work,
                exterior=step.exterior_work,
                before=step.stored_start,
                after=step.stored_end,
                liquid=step.liquid_heat,
                wall=step.wall_heat,
                residual=step.residual,
            )
            expected = dict(
                p=1 + u / 4,
                q=sign * u,
                port=u,
                u=u,
                volume=12 + u / 2,
                boundary=pin * u / 2,
                rest=-(3 + u / 2) / 4,
                active=u / 8,
                exterior=-u / 4,
                before=1,
                after=(1 + u / 2) ** 2 / 4,
                liquid=u**2 / 4,
                wall=u**2 / 16,
                residual=0,
            )
            yield compare(f"wall {u}, orientation {sign}", actual, expected)


def solvability():
    """Component balance, independently chosen gauges and genuine pressure ports."""
    from cells.models.tube_network import Edge, Network, Wall

    # Roles 0,1 are floating with parallel edges. 2 is an isolated rigid
    # node. 3,4 have a pressure port. 5,6 have a wall. 7 is an isolated wall.
    edges = ((0, 1, 2), (0, 1, 1), (3, 4, 2), (5, 6, 2))
    layouts = (tuple(range(8)), tuple(reversed(range(8))), (6, 5, 0, 4, 3, 2, 7, 1))
    for ix, node in enumerate(layouts):
        for sign in (-1, 1):
            net = Network(
                8,
                tuple(
                    Edge(node[a], node[b], g) if sign == 1 else Edge(node[b], node[a], g)
                    for a, b, g in edges
                ),
            )
            pins = {node[3]: 7.0}
            # With h=2 and compliance 1, each storage rate is p - base.
            walls = {node[6]: Wall(10, 10, 1, exterior=3), node[7]: Wall(10, 10, 1, active=4)}
            gauge = min(node[:2])
            gauges = tuple(sorted((gauge, node[2])))
            name = f"layout {ix}, orientation {sign}"
            for u in (-1, 0, 1):
                s = [0.0] * 8
                s[node[0]], s[node[1]] = 3 * u, -3 * u
                s[node[4]], s[node[5]], s[node[7]] = -4 * u, 2 * u, -u
                step = net.step(2, walls, pressure=pins, injection=tuple(s))
                f = step.flow
                # The reference node of the floating pair keeps its
                # prescribed injection. Only the real port supplies 4u.
                a = 0 if gauge == node[0] else u
                expected = {
                    "p": (a, a - u, 0, 7, 7 - 2 * u, 3 + 3 * u, 3 + 2 * u, 4 - u),
                    "s": (3 * u, -3 * u, 0, 4 * u, -4 * u, 2 * u, 0, -u),
                    "u": (0, 0, 0, 0, 0, 0, 2 * u, -u),
                    "q": tuple(sign * u * x for x in (2, 1, 4, 2)),
                    "v": (10 + 4 * u, 10 - 2 * u),
                }
                actual = {
                    "p": tuple(f.pressure[i] for i in node),
                    "s": tuple(f.source[i] for i in node),
                    "u": tuple(f.rate[i] for i in node),
                    "q": f.discharge,
                    "v": (step.volume[node[6]], step.volume[node[7]]),
                }
                row = compare(
                    f"{name}, drive {u}",
                    dict(heat=f.heat_rate, residual=step.residual),
                    dict(heat=13 * u * u, residual=0),
                )
                row.update(
                    fields=actual, reference=expected, gauges=f.gauges, expected_gauges=gauges
                )
                row["passed"] &= tuple(sorted(f.gauges)) == gauges and all(
                    math.isclose(x, y, rel_tol=2e-13, abs_tol=2e-14)
                    for k in expected
                    for x, y in zip(actual[k], expected[k], strict=True)
                )
                yield row

            # Opposite deficits in different rigid components sum to zero.
            # A pressure reference must never cover either deficit.
            for deficit in (-1, 1):
                s = [0.0] * 8
                s[node[0]], s[node[1]], s[node[2]] = 3, -3 - deficit, deficit
                assert sum(s) == 0
                refused = None
                try:
                    net.step(2, walls, pressure=pins, injection=tuple(s))
                except ValueError as exc:
                    refused = str(exc)
                yield dict(
                    case=f"{name}, imbalance {deficit}",
                    injection=s,
                    refused=refused,
                    passed=refused == "unbalanced floating component",
                )


def bridge():
    """A compliant bridge with an exact scalar relaxation and steady through-flow."""
    from cells.models.tube_network import Edge, Network, Wall

    # Edges AB, AC, CB, BD, CD. Eliminate rigid C. The resistance seen
    # by wall B is 8/31 and its equilibrium pressure is 19/8 Pa.
    edges = ((0, 1, 2), (0, 2, 3), (2, 1, 1), (1, 3, 1), (2, 3, 4))
    pins = {0: 31 / 8, 3: 0.0}
    steady_heat = 2325 / 64
    for sign in (-1, 1):
        net = Network(4, tuple(Edge(a, b, g) if sign == 1 else Edge(b, a, g) for a, b, g in edges))
        f = net.steady(pressure=pins)
        yield compare(
            f"steady bridge {sign}",
            dict(
                b=f.pressure[1],
                c=f.pressure[2],
                q=f.discharge[2],
                supply=f.source[0],
                exit=f.source[3],
                heat=f.heat_rate,
            ),
            dict(
                b=19 / 8, c=14 / 8, q=-sign * 5 / 8, supply=75 / 8, exit=-75 / 8, heat=steady_heat
            ),
        )

        # Choose C=31/16, rest=33/8, external + active = 3/8. Thus V*=8.
        # Vary the dimensionless step h/tau across the sign-change threshold,
        # then refine a fixed duration of one tau in each direction.
        for drag, delta in product((0.0, 0.25), (-2, 2)):
            tau = Fraction(31, 16) * (Fraction(8, 31) + Fraction(drag))
            for duration, n in ((4, 1), (2, 1), (1, 1), (1, 4), (1, 8), (1, 16)):
                h = duration * tau / n
                factor = (2 * tau - h) / (2 * tau + h)
                v = 8.0 + delta
                for _ in range(n):
                    step = net.step(
                        float(h),
                        {1: Wall(v, 33 / 8, 31 / 16, drag=drag, exterior=1 / 8, active=1 / 4)},
                        pressure=pins,
                    )
                    v = step.volume[1]
                # Use a power of the exact multiplier, never the preceding
                # engine value, to predict the pressure and rate in the last interval.
                u = -2 * delta * factor ** (n - 1) / (2 * tau + h)
                b = Fraction(19, 8) - Fraction(8, 31) * u
                c = (3 * Fraction(31, 8) + b) / 8
                f = step.flow
                actual = dict(
                    volume=v,
                    rate=f.rate[1],
                    b=f.pressure[1],
                    c=f.pressure[2],
                    q=f.discharge[2],
                    liquid=step.liquid_heat,
                    wall=step.wall_heat,
                )
                expected = dict(
                    volume=float(8 + delta * factor**n),
                    rate=float(u),
                    b=float(b),
                    c=float(c),
                    q=sign * float(c - b),
                    liquid=float(h * (Fraction(steady_heat) + Fraction(8, 31) * u**2)),
                    wall=float(h * Fraction(drag) * u**2),
                )
                row = compare(
                    f"bridge {sign}, drag {drag}, offset {delta}, {duration} tau in {n}",
                    actual,
                    expected,
                )
                row.update(
                    tau_s=float(tau),
                    multiplier=float(factor),
                    continuous_volume=8 + delta * math.exp(-duration),
                )
                yield row


def carriage():
    from cells.models.tube_network import Edge, Network
    from cells.models.tube_transport import Pool, carry

    # One mixed reservoir and one layered chamber. Reverse both port and edge.
    mixed, core, rim = Pool(0, "mixed", "X"), Pool(1, "core", "X"), Pool(1, "rim", "X")
    for q in (-1, 0, 1):
        for c in (0, 3):
            out = carry(
                Network(2, (Edge(0, 1, 2.0),)),
                0.5,
                volume=(8, 12),
                layered=(False, True),
                species=("X",),
                discharge=(q,),
                source=(q, 0),
                amount={mixed: 8 * c, core: 6 * c, rim: 6 * c},
                axial=(0.5,),
                radial=(0, 0.25),
                inlet={(0, "X"): c} if q > 0 else {},
            )
            actual = dict(
                mixed=out.amount[mixed],
                core=out.amount[core],
                rim=out.amount[rim],
                volume=out.volume[1],
                core_c=out.concentration[core],
                rim_c=out.concentration[rim],
                core_face=out.faces[0, "core", "X"],
                rim_face=out.faces[0, "rim", "X"],
                radial=out.radial[core],
                boundary=sum(out.supplied.values()) - sum(out.removed.values()),
                peak=out.max_debit,
            )
            # Gross liquid debits still count at zero concentration.
            peak = max((abs(q) + 0.5) / 16, (0.5 + max(q / 4, -3 * q / 4)) / 12)
            expected = dict(
                mixed=8 * c,
                core=(6 + q / 4) * c,
                rim=(6 + q / 4) * c,
                volume=12 + q / 2,
                core_c=c,
                rim_c=c,
                core_face=3 * q * c / 8,
                rim_face=q * c / 8,
                radial=q * c / 8,
                boundary=q * c / 2,
                peak=peak,
            )
            yield compare(f"uniform {c}, flow {q}", actual, expected)


def gradients():
    """Use distinct donor concentrations, then reverse the edge declaration."""
    from cells.models.tube_network import Edge, Network
    from cells.models.tube_transport import Pool, carry

    mixed, core, rim = Pool(0, "mixed", "X"), Pool(1, "core", "X"), Pool(1, "rim", "X")
    # Half-second packets in amol, tabulated for mixed/core/rim at 2/5/1 µM.
    # Diffusion alone contributes (-3/8, 1/8, 1/2) at every flow. The
    # last column is the reservoir receipt at 7 µM or withdrawal at 2 µM.
    for q, fc, fr, cross, port in (
        (-1, -9 / 4, 0, 3 / 8, -1),
        (0, -3 / 8, 1 / 8, 1 / 2, 0),
        (1, 3 / 8, 3 / 8, 9 / 8, 7 / 2),
    ):
        for sign in (-1, 1):
            a, b = (0, 1) if sign == 1 else (1, 0)
            out = carry(
                Network(2, (Edge(a, b, 2),)),
                0.5,
                volume=(8, 12),
                layered=(False, True),
                species=("X",),
                discharge=(sign * q,),
                source=(q, 0),
                amount={mixed: 16, core: 30, rim: 6},
                axial=(0.5,),
                radial=(0, 0.25),
                inlet={(0, "X"): 7} if q > 0 else {},
            )
            volume = 6 + q / 4
            expected = dict(
                core_face=sign * fc,
                rim_face=sign * fr,
                radial=cross,
                port=port,
                mixed=16 + port - fc - fr,
                core=30 + fc - cross,
                rim=6 + fr + cross,
                mixed_c=(16 + port - fc - fr) / 8,
                core_c=(30 + fc - cross) / volume,
                rim_c=(6 + fr + cross) / volume,
            )
            actual = dict(
                core_face=out.faces[0, "core", "X"],
                rim_face=out.faces[0, "rim", "X"],
                radial=out.radial[core],
                port=math.fsum(out.supplied.values()) - math.fsum(out.removed.values()),
                mixed=out.amount[mixed],
                core=out.amount[core],
                rim=out.amount[rim],
                mixed_c=out.concentration[mixed],
                core_c=out.concentration[core],
                rim_c=out.concentration[rim],
            )
            row = compare(f"gradient {q}, orientation {sign}", actual, expected)
            row["within_donors"] = all(
                1 <= x <= (7 if q > 0 else 5) for x in out.concentration.values()
            )
            row["passed"] &= row["within_donors"]
            yield row


def pulse_profile(n, p, sign, returned):
    """Exact binomial packet weights. The pulse cannot reach the ring seam."""
    m = n // 4
    weights = [math.comb(m, i) * p**i * (1 - p) ** (m - i) for i in range(m + 1)]
    profile = [Fraction(0)] * n
    for i, forward in enumerate(weights):
        for j, reverse in enumerate(weights if returned else (1,)):
            profile[n // 2 + sign * (i - j)] += forward * reverse
    assert sum(profile) == 1
    return list(map(float, profile))


def pulse():
    """Compare every bin at both stroke ends. Even the full return profile hides a layer swap."""
    from cells.models.tube_network import Edge, Network
    from cells.models.tube_transport import Pool, carry

    for n, sign in product((16, 32, 64), (-1, 1)):
        net = Network(n, tuple(Edge(i, (i + 1) % n, 1.0) for i in range(n)))
        layers = {"core": Fraction(3, 4), "rim": Fraction(1, 4)}
        stock = {Pool(i, layer, "X"): float(i == n // 2) for i in range(n) for layer in layers}
        for returned in (False, True):
            q = -sign if returned else sign
            for _ in range(n // 4):
                stock = carry(
                    net,
                    0.5 / n,
                    volume=(1 / n,) * n,
                    layered=(True,) * n,
                    species=("X",),
                    amount=stock,
                    discharge=(q,) * n,
                    source=(0.0,) * n,
                ).amount
            for layer, p in layers.items():
                expected = pulse_profile(n, p, sign, returned)
                measured = [stock[Pool(i, layer, "X")] for i in range(n)]
                x = [i / n - 0.5 for i in range(n)]
                mean = math.fsum(a * b for a, b in zip(measured, x, strict=True))
                variance = math.fsum(a * (b - mean) ** 2 for a, b in zip(measured, x, strict=True))
                actual = dict(mass=math.fsum(measured), mean=mean, variance=variance)
                reference = dict(
                    mass=1.0,
                    mean=0.0 if returned else float(p) * sign / 4,
                    variance=float(p * (1 - p)) / ((2 if returned else 4) * n),
                )
                row = compare(
                    f"{n} {layer} {sign} " + ("return" if returned else "out"), actual, reference
                )
                row["profile_l1"] = math.fsum(
                    abs(a - b) for a, b in zip(measured, expected, strict=True)
                )
                swapped = pulse_profile(n, 1 - p, sign, returned)
                row["swapped_profile_l1"] = math.fsum(
                    abs(a - b) for a, b in zip(measured, swapped, strict=True)
                )
                row["passed"] &= (
                    min(measured) >= 0
                    and row["profile_l1"] <= 2e-13
                    and (row["swapped_profile_l1"] <= 2e-13) == returned
                )
                yield row


def pin_checks():
    """Reindex the very same pinned network. Always compare to the original data."""
    from cells.models.tube_network import Edge, Network

    for b_pressure in (2.0**-40, 2.0**-44, -(2.0**-44)):
        for a, b, c in permutations(range(3)):
            pins = {a: 1024.0, b: b_pressure, c: 0.0}
            g = 1 / abs(b_pressure)
            net = Network(3, (Edge(a, b, 2.0**-10), Edge(b, c, g)))
            expected = float(Fraction(g) * (Fraction(pins[b]) - Fraction(pins[c])))
            row = dict(case="pins", abc=[a, b, c], middle=b_pressure, expected=expected)
            try:
                flow = net.steady(pressure=pins)
            except ValueError as exc:
                # A specific resolution refusal is safe for the stress inputs only.
                ok = (
                    abs(b_pressure) == 2.0**-44
                    and "pressure" in str(exc).lower()
                    and "unresolved" in str(exc).lower()
                )
                yield dict(row, refused=str(exc), passed=ok)
                continue
            ok = all(flow.pressure[i] == p for i, p in pins.items())
            yield dict(
                row,
                returned=flow.pressure[b],
                actual=flow.discharge[1],
                passed=ok and flow.discharge[1] == expected,
            )


def wall_checks():
    """Two exact pins can coexist with a lost wall load. Test the original law."""
    from cells.models.tube_network import Edge, Network, Wall

    left, right = 2.0**-10, 2.0**45
    compliance = 2.0**44
    # At h = 1, V = R and zero drag the pressure is base + z*u. The
    # unshifted two-edge balance with injection -1 fixes u independently.
    z = Fraction(1, 2) / Fraction(compliance)
    g = Fraction(left) + Fraction(right)
    for scale in (2.0**-41, 2.0**-42, 2.0**-44):
        full = 16.0 if scale == 2.0**-41 else 8.0
        for old, base in ((full, scale), (full, -scale), (0.5, scale)):
            drive = Fraction(left) * 1024 - 1 - g * Fraction(base)
            u = drive / (1 + g * z)
            end = Fraction(old) + u
            target = float(Fraction(base) + z * u)
            # Around -1024 the spacing doubles on the negative side. At a
            # negative load of 2^-42 the solved head can be lost even when
            # the load survives. Retain this as a distinct refusal case.
            vulnerable = any((p - 1024.0) + 1024.0 != p for p in (base, target))
            for a, b, c in permutations(range(3)):
                net = Network(3, (Edge(a, b, left), Edge(b, c, right)))
                pins = {a: 1024.0, c: 0.0}
                wall = Wall(old, old, compliance, active=base)
                source = tuple(-1.0 if i == b else 0.0 for i in range(3))
                row = dict(
                    case="wall",
                    abc=[a, b, c],
                    old=old,
                    base=base,
                    exact_rate=str(u),
                    trial_volume=float(end),
                    positive_trial=end > 0,
                    allow_resolution_refusal=vulnerable,
                )
                try:
                    step = net.step(1.0, {b: wall}, pressure=pins, injection=source)
                except ValueError as exc:
                    unresolved = "unresolved" in str(exc).lower() and (
                        "pressure" in str(exc).lower() or "balance" in str(exc).lower()
                    )
                    ok = (end <= 0 and "depleted volume" in str(exc)) or (vulnerable and unresolved)
                    yield dict(row, refused=str(exc), resolution_refusal=unresolved, passed=ok)
                    continue
                f = step.flow
                # Measure a pressure residual in rate units. An absolute
                # tolerance in Pa alone hides the effect of a very soft wall.
                implied_rate = (Fraction(f.pressure[b]) - Fraction(base)) / z
                ok = (
                    end > 0
                    and all(f.pressure[i] == p for i, p in pins.items())
                    and math.isclose(f.pressure[b], target, rel_tol=2e-13)
                    and math.isclose(f.rate[b], float(u), rel_tol=2e-13)
                    and math.isclose(f.rate[b], float(implied_rate), rel_tol=2e-13)
                    and math.isclose(step.volume[b], float(end), rel_tol=2e-13)
                )
                yield dict(
                    row,
                    rate=f.rate[b],
                    wall_rate=float(implied_rate),
                    returned_volume=step.volume[b],
                    energy_residual=step.residual,
                    passed=ok,
                )


def endpoints():
    """A single port and one wall. Require strictly positive final volume."""
    from dataclasses import asdict

    from cells.models.tube_network import Edge, Network, Wall

    def trials():
        # At unit step, g, C and V, a = 3/2 empties the wall exactly.
        # Changing rest and drag moves the boundary to 5/2.
        for delta in (-0.25, 0.0, 0.25):
            yield "static", 0.0, 1.0, Wall(1.0, 1.0, 1.0, active=1.5 + delta)
            yield (
                "moving",
                0.0,
                1.0,
                Wall(1.0, 1.0, 1.0, drag=0.5, rest_end=2.0, active=2.5 + delta),
            )
        # A common port/exterior shift leaves every exact trial unchanged.
        for pin in (0.0, 1024.0):
            yield "balanced", pin, 2.0**45, Wall(0.5, 0.5, 2.0**44, exterior=pin)
            for v, active in ((0.5, 2.0**-44), (8.0, 2.0**-44), (8.0, -(2.0**-44))):
                yield "offset", pin, 2.0**45, Wall(v, v, 2.0**44, exterior=pin, active=active)
        # Here V - R loses V before the active term can cancel -R.
        for v in (2.0**-53, 2.0**-54):
            yield "elastic", 0.0, 6.0, Wall(v, 1.0, 1.0, active=1.0)

    for name, pin, g, wall in trials():
        # These two forms agree exactly on the original binary64 inputs.
        # Neither consumes the engine's reduced wall pressure or solved rate.
        v, c, r, target, drag, active, exterior = map(
            Fraction,
            (
                wall.volume,
                wall.compliance,
                wall.rest,
                wall.target,
                wall.drag,
                wall.active,
                wall.exterior,
            ),
        )
        gap = Fraction(pin) - exterior - active
        conductance = Fraction(g)
        u = (gap - (v - (r + target) / 2) / c) / (1 / conductance + drag + 1 / (2 * c))
        end = v + u
        margin = (2 * c + conductance * (2 * c * drag - 1)) * v + conductance * (
            r + target + 2 * c * gap
        )
        assert margin == end * (2 * c + conductance * (2 * c * drag + 1))
        for a, b in permutations(range(2)):
            for sign in (-1, 1):
                edge = Edge(a, b, g) if sign > 0 else Edge(b, a, g)
                net = Network(2, (edge,))
                row = dict(
                    case=name,
                    port_node=a,
                    orientation=sign,
                    port_Pa=pin,
                    conductance=g,
                    wall=asdict(wall),
                    exact_rate=str(u),
                    trial_volume=str(end),
                    margin=str(margin),
                    positive_trial=end > 0,
                )
                try:
                    step = net.step(1.0, {b: wall}, pressure={a: pin})
                except ValueError as exc:
                    msg = str(exc).lower()
                    unresolved = "unresolved" in msg and any(
                        term in msg for term in ("pressure", "balance", "volume", "wall")
                    )
                    ok = (end <= 0 and "depleted volume" in msg) or (
                        unresolved and (end <= 0 or (name == "offset" and pin != 0))
                    )
                    yield dict(row, refused=str(exc), passed=ok)
                    continue
                ok = (
                    end > 0
                    and step.flow.pressure[a] == pin
                    and math.isclose(step.flow.rate[b], float(u), rel_tol=2e-13)
                    and math.isclose(step.volume[b], float(end), rel_tol=2e-13)
                )
                yield dict(
                    row,
                    rate=step.flow.rate[b],
                    returned_volume=step.volume[b],
                    energy_residual=step.residual,
                    passed=ok,
                )


def wall_bounds():
    """A local pressure range and a long step with a sub-ulp load."""
    from cells.models.tube_network import Edge, Network, Wall

    # In one component a wall with load b and unit storage coefficient
    # satisfies p = b + u, u = -2p. Elsewhere injection s between pins
    # 1 and 0 gives 2p = 1 + s. Only zero-injection components are passive.
    for b, s, sign in product((-3.0, 3.0), (-10.0, 0.0, 10.0), (-1, 1)):
        edges = ((0, 1, 2), (2, 3, 1), (3, 4, 1))
        net = Network(5, tuple(Edge(i, j, g) if sign > 0 else Edge(j, i, g) for i, j, g in edges))
        row = dict(case="components", load_Pa=b, injection_pL_s=s, orientation=sign)
        try:
            step = net.step(
                2.0,
                {1: Wall(10, 10, 1, active=b)},
                pressure={0: 0, 2: 1, 4: 0},
                injection=(0, 0, 0, s, 0),
            )
        except ValueError as exc:
            yield dict(row, refused=str(exc), passed=False)
            continue
        p = step.flow.pressure
        measured = dict(wall=p[1], middle=p[3], rate=step.flow.rate[1], volume=step.volume[1])
        expected = dict(wall=b / 3, middle=(1 + s) / 2, rate=-2 * b / 3, volume=10 - 4 * b / 3)
        result = compare(row["case"], measured, expected)
        result["range_ok"] = min(0, b) <= p[1] <= max(0, b) and ((0 <= p[3] <= 1) == (s == 0))
        result["passed"] = result["passed"] and result["range_ok"]
        yield row | result

    # The common offset cancels before computing the independent rate.
    # Keep g as the exact input word. At 1024 Pa both signs of 2^-44
    # disappear from the rounded load. A zero rate passes the rate test
    # alone, but retaining the initial 1 pL misses the volume tolerance.
    h, c, g = 10**12, 10**11, Fraction(0.1)
    tol = Fraction(1e-10)
    for pin, a, sign in product((0.0, 1024.0), (0.0, -(2.0**-44), 2.0**-44), (-1, 1)):
        u = -Fraction(a) / (1 / g + Fraction(h, 2 * c))
        end = 1 + h * u
        lost = a != 0 and pin + a == pin
        row = dict(
            case="long_step",
            orientation=sign,
            pin_Pa=pin,
            active_Pa=a,
            exact_rate_pL_s=str(u),
            exact_volume_pL=str(end),
            unresolved_allowed=lost and abs(u) < tol < abs(end - 1),
        )
        edge = Edge(0, 1, float(g)) if sign > 0 else Edge(1, 0, float(g))
        try:
            step = Network(2, (edge,)).step(
                h, {1: Wall(1, 1, c, exterior=pin, active=a)}, pressure={0: pin}
            )
        except ValueError as exc:
            ok = row["unresolved_allowed"] and str(exc) == "unresolved wall pressure balance"
            yield dict(row, refused=str(exc), passed=ok)
            continue
        rate = Fraction(step.flow.rate[1])
        trial = 1 + h * rate
        volume = step.volume[1]
        checks = dict(
            pin=step.flow.pressure[0] == pin,
            rate=abs(rate - u) <= tol * max(1, abs(rate)),
            volume=abs(trial - end) <= tol * max(1, trial),
            rounding=volume in (float(trial), 1 + float(h * rate)),
        )
        yield dict(
            row,
            rate_pL_s=float(rate),
            volume_pL=volume,
            energy_residual_fJ=step.residual,
            checks=checks,
            passed=all(checks.values()),
        )


def withdrawal(kind, rates, order):
    """Every permutation preserves the physical graph and recipient of each rate."""
    from cells.models.tube_network import Edge, Network
    from cells.models.tube_transport import Pool, Transfer, carry, redistribute

    if kind == "axial":
        # Use diffusion alone. Each term splits into two exact binary halves.
        edges = tuple(Edge(0, i + 1, 1.0) for i in order)
        carry(
            Network(4, edges),
            1.0,
            volume=(1.0,) * 4,
            layered=(False,) * 4,
            species=("X",),
            amount={Pool(i, "mixed", "X"): 0.0 for i in range(4)},
            discharge=(0.0,) * 3,
            source=(0.0,) * 4,
            axial=tuple(rates[i] for i in order),
        )
        return
    species = ("A", "B", "C", "D")
    donor, *dest = [Pool(0, "mixed", s) for s in species]
    amount = {donor: 1.0, **{p: 0.0 for p in dest}}
    transfers = tuple(Transfer(donor, dest[i], rates[i]) for i in order)
    if kind == "partition":
        redistribute(amount, transfers, 1.0)
    else:
        carry(
            Network(1, ()),
            1.0,
            volume=(1.0,),
            layered=(False,),
            species=species,
            amount=amount,
            discharge=(),
            source=(0.0,),
            reaction=lambda *_: transfers,
        )


def debit_checks():
    # Moving the last rate by one representable step crosses the exact limit
    # even when rounding the final sum once would still give the same word.
    for kind, first, cap in (
        ("reaction", 0.4, 0.90),
        ("axial", 0.4, 0.90),
        ("partition", 0.5, 1.0),
    ):
        triples = [
            (0.3, first, t)
            for t in (0.125, math.nextafter(0.2, 0.0), 0.2, math.nextafter(0.2, math.inf), 0.25)
        ]
        if kind == "partition":
            triples.append((1.0, 2.0**-54, 2.0**-54))
        for rates in triples:
            excess = sum(map(Fraction, rates)) - Fraction(cap)
            for order in permutations(range(3)):
                refusal = None
                try:
                    withdrawal(kind, rates, order)
                except ValueError as exc:
                    refusal = str(exc)
                reason = "outgoing liquid" if kind == "axial" else "gross debit"
                ok = refusal is None if excess <= 0 else reason in (refusal or "")
                yield dict(
                    case=kind,
                    rates=rates,
                    order=order,
                    cap=cap,
                    exact_excess=str(excess),
                    expect_accept=excess <= 0,
                    refused=refusal,
                    passed=ok,
                )


def cycles():
    """Two clear grounded ports exchange liquid with a tracer-filled chamber."""
    from cells.models.tube_network import Edge, Network, Wall
    from cells.models.tube_transport import Pool, carry

    # The prescribed rest volume changes by +2 and -2. With C=1, drag=1/4
    # and total incident conductance 4, the midpoint equation reduces to
    # u = (rest_start + rest_end)/2 - V. Keep each edge orientation explicit.
    rest = (8, 10, 8, 8, 8)
    volume_ref = (8, 9, 9, 8, 8)
    storage = (0, 0.5, 0.5, 0, 0)
    left, middle, right = (Pool(i, "mixed", "X") for i in range(3))
    core, rim = Pool(1, "core", "X"), Pool(1, "rim", "X")
    for fill, drain, sl, sr, layers in product((1, 3), (1, 3), (-1, 1), (-1, 1), (False, True)):
        label = f"fill={fill}/4 drain={drain}/4 orient={sl},{sr} layered={layers}"
        volume = (8.0, 8.0, 8.0)
        amount = {left: 0.0, right: 0.0, **({core: 4.0, rim: 4.0} if layers else {middle: 8.0})}
        ql = qr = work = heat = drag = 0.0
        # After filling the two layer concentrations are 5/6 and 17/18.
        # Only the drainage stroke exports tracer from the middle.
        washed = 31 / 36 if layers else 8 / 9
        for i, u in enumerate((1, 0, -1, 0)):
            a = fill if i < 2 else drain
            left_edge = Edge(0, 1, a) if sl == 1 else Edge(1, 0, a)
            right_edge = Edge(1, 2, 4 - a) if sr == 1 else Edge(2, 1, 4 - a)
            net = Network(3, (left_edge, right_edge))
            wall = Wall(volume[1], rest[i], 1.0, drag=0.25, rest_end=rest[i + 1])
            step = net.step(1.0, {1: wall}, pressure={0: 0.0, 2: 0.0})
            f = step.flow
            out = carry(
                net,
                1.0,
                volume=volume,
                layered=(False, layers, False),
                species=("X",),
                amount=amount,
                discharge=f.discharge,
                source=f.source,
                inlet={(j, "X"): 0.0 for j, s in enumerate(f.source) if s > 0},
            )
            volume, amount = out.volume, out.amount
            delivered = 0.0 if i < 2 else washed
            actual = dict(
                p=f.pressure[1],
                q_left=sl * f.discharge[0],
                q_right=sr * f.discharge[1],
                port_left=f.source[0],
                port_right=f.source[2],
                rate=f.rate[1],
                wall_volume=step.volume[1],
                tracer_volume=volume[1],
                port0_volume=volume[0],
                port2_volume=volume[2],
                start=step.stored_start,
                end=step.stored_end,
                work=step.rest_work,
                boundary=step.boundary_work,
                liquid=step.liquid_heat,
                drag=step.wall_heat,
                residual=step.residual,
                left=amount[left],
                right=amount[right],
                supplied=sum(out.supplied.values()),
                removed=sum(out.removed.values()),
            )
            reference = dict(
                p=-u / 4,
                q_left=a * u / 4,
                q_right=-(4 - a) * u / 4,
                port_left=a * u / 4,
                port_right=(4 - a) * u / 4,
                rate=u,
                wall_volume=volume_ref[i + 1],
                tracer_volume=volume_ref[i + 1],
                port0_volume=8,
                port2_volume=8,
                start=storage[i],
                end=storage[i + 1],
                work=float(i == 0),
                boundary=0,
                liquid=u * u / 4,
                drag=u * u / 4,
                residual=0,
                left=delivered * drain / 4,
                right=delivered * (4 - drain) / 4,
                supplied=0,
                removed=0,
            )
            if layers:
                actual.update(core=amount[core], rim=amount[rim], radial=out.radial[core])
                reference.update(
                    core=15 / 4 if i < 2 else 121 / 36,
                    rim=17 / 4 if i < 2 else 136 / 36,
                    radial=(1 / 4, 0, -17 / 72, 0)[i],
                )
            else:
                actual.update(mixed=amount[middle])
                reference.update(mixed=8 - delivered)
            yield compare(f"{label} step {i + 1}", actual, reference)
            ql += sl * f.discharge[0]
            qr += sr * f.discharge[1]
            work += step.rest_work
            heat += step.liquid_heat
            drag += step.wall_heat
        delta = (fill - drain) / 4
        # Each conductance is active for 2 s. Integrating both discharges
        # gives a floor on the liquid heat even when the heat itself is not read.
        left_g, right_g = 2 * (fill + drain), 2 * (8 - fill - drain)
        floor = ql**2 / left_g + qr**2 / right_g
        yield compare(
            f"{label} total",
            dict(
                left=ql,
                right=qr,
                work=work,
                heat=heat,
                heat_above_floor=heat - floor,
                drag=drag,
                tracer=sum(amount.values()),
                exported=amount[left] + amount[right],
            ),
            dict(
                left=delta,
                right=delta,
                work=1,
                heat=0.5,
                heat_above_floor=0.5 if fill == drain else 7 / 16,
                drag=0.5,
                tracer=8,
                exported=washed,
            ),
        )


def decay_interval(v, delta, h):
    """Image of the two volumes adjacent to v under the exact inverse step."""
    lo, hi = sorted((Fraction(math.nextafter(v, end)) - 8) / delta for end in (-math.inf, math.inf))
    if not -1 < lo <= hi < 1:
        raise ValueError("volume neighbors do not enclose a finite positive time")
    return tuple(Fraction(h) * (1 + x) / (2 * (1 - x)) for x in (lo, hi))


def outward(lo, hi):
    """Preserve the rational enclosure when reporting JSON numbers."""
    a, b = float(lo), float(hi)
    return [
        math.nextafter(a, -math.inf) if a > lo else a,
        math.nextafter(b, math.inf) if b < hi else b,
    ]


def load_decays():
    """Infer the midpoint relaxation from two outlet loads and test a third."""
    from cells.models.tube_network import Edge, Network, Wall

    loads = (0.5, 1.0, 2.0)
    for c, drag, h, sign, delta in product((1, 2), (0, 0.25), (0.25, 2, 8), (-1, 1), (-1, 1)):
        label = f"C={c} drag={drag} h={h} orientation={sign} initial={delta}"
        a, b = (0, 1) if sign == 1 else (1, 0)
        observed = []
        bounds = []
        volumes = []
        for resistance in loads:
            net = Network(2, (Edge(a, b, 1 / resistance),))
            wall = Wall(8 + delta, 8, c, drag=drag)
            step = net.step(h, {1: wall}, pressure={0: 0.0})
            z = (step.volume[1] - 8) / delta
            # z can be zero or negative. The midpoint update still has a
            # unique positive relaxation time for every -1 < z < 1.
            if not -1 < z < 1:
                yield dict(case=label, resistance=resistance, multiplier=z, passed=False)
                break
            observed.append(h * (1 + z) / (2 * (1 - z)))
            volumes.append(step.volume[1])
            bounds.append(decay_interval(step.volume[1], delta, h))
        else:
            t1, t2, t3 = observed
            r1, r2, r3 = loads
            slope = (t2 - t1) / (r2 - r1)
            t3_predicted = t1 + slope * (r3 - r1)
            # R3-R1 = 3(R2-R1). Propagate volume rounding separately from
            # the relative comparison of two times. Extrapolation reverses
            # the endpoint order for the first load.
            (lo1, hi1), (lo2, hi2), (lo3, hi3) = bounds
            low, high = 3 * lo2 - 2 * hi1, 3 * hi2 - 2 * lo1
            neighbors = all(
                lo <= c * (Fraction(r) + Fraction(drag)) <= hi
                for r, (lo, hi) in zip(loads, bounds, strict=True)
            )
            overlap = max(low, lo3) <= min(high, hi3)
            row = compare(
                label,
                dict(
                    compliance=slope,
                    intercept=t1 - slope * r1,
                    third=t3,
                    third_from_first_two=t3,
                ),
                dict(
                    compliance=c,
                    intercept=c * drag,
                    third=c * (r3 + drag),
                    third_from_first_two=t3_predicted,
                ),
            )
            row.update(
                volume_pL=volumes,
                recovered_s=observed,
                predicted_interval_s=outward(low, high),
                third_interval_s=outward(lo3, hi3),
                third_error_s=t3 - t3_predicted,
                original_abs_screen=abs(t3 - t3_predicted) <= 2e-14,
                within_neighbors=neighbors,
                overlap=overlap,
                passed=row["passed"] and neighbors and overlap,
            )
            yield row


def product_checks():
    """One rate, so accumulation order cannot explain a disputed reserve decision."""
    from cells.models.tube_network import Edge, Network
    from cells.models.tube_transport import Pool, Transfer, carry

    donor, recipient = (Pool(0, "mixed", s) for s in ("X", "Y"))
    for kind, stock, cap in product(("reaction", "axial"), (1.0, 3.0, 5.0, 7.0), (0.5, 0.9)):
        rounded = cap * stock
        for rate in (math.nextafter(rounded, 0.0), rounded, math.nextafter(rounded, math.inf)):
            excess = Fraction(rate) - Fraction(cap) * Fraction(stock)
            refusal = None
            try:
                if kind == "reaction":
                    carry(
                        Network(1, ()),
                        1.0,
                        volume=(1.0,),
                        layered=(False,),
                        species=("X", "Y"),
                        amount={donor: stock, recipient: 0.0},
                        discharge=(),
                        source=(0.0,),
                        cap=cap,
                        reaction=lambda *_args, rate=rate: (Transfer(donor, recipient, rate),),
                    )
                else:
                    # Equal binary halves add exactly. Zero amounts isolate the liquid guard.
                    carry(
                        Network(2, (Edge(0, 1, 1.0),)),
                        1.0,
                        volume=(stock, stock),
                        layered=(False, False),
                        species=("X",),
                        amount={donor: 0.0, Pool(1, "mixed", "X"): 0.0},
                        discharge=(0.0,),
                        source=(0.0, 0.0),
                        axial=(rate,),
                        cap=cap,
                    )
            except ValueError as exc:
                refusal = str(exc)
            reason = "outgoing liquid" if kind == "axial" else "gross debit"
            ok = refusal is None if excess <= 0 else reason in (refusal or "")
            yield dict(
                case=kind,
                stock=stock,
                cap=cap,
                rate=rate,
                exact_excess=str(excess),
                expect_accept=excess <= 0,
                refused=refusal,
                passed=ok,
            )


def remainder_checks():
    """A legal donor remainder can vanish even when the guard agrees.

    Form every individual packet exactly. Move the gross sum across the
    old stock by one tick, with an optional credit from a separate pool.
    Both guards use a cap of one. No concentration tolerance applies.
    """
    from cells.models.tube_network import Network
    from cells.models.tube_transport import Pool, Transfer, carry, redistribute

    species = ("A", "B", "C", "D", "E")
    donor, *targets, source = [Pool(0, "mixed", s) for s in species]
    h = 1 / 8
    for exponent, credit_ticks in product((0, -1020), (0, 1)):
        stock = 2.0**exponent
        tick = stock / 2**54
        credit = credit_ticks * tick
        initial = {donor: stock, source: tick, **{p: 0.0 for p in targets}}
        for excess in (-2, -1, 0, 1):
            # -2 is an exactly representable gross amount. The other
            # three round to stock, despite requiring different answers.
            units = (2**53, 2**53 - (2 if excess == -2 else 1), max(0, 1 + excess))
            rates = tuple(u * tick / h for u in units)
            packets = tuple(Fraction(h) * Fraction(r) for r in rates)
            incoming = Fraction(h) * Fraction(credit / h)
            left = Fraction(stock) - sum(packets)
            assert left == -excess * Fraction(tick) and incoming == Fraction(credit)
            assert float(sum(packets)) == (stock if excess >= -1 else stock - 2 * tick)
            expected = {
                donor: left + incoming,
                source: Fraction(tick) - incoming,
                **dict(zip(targets, packets, strict=True)),
            }
            assert all(Fraction(float(x)) == x for x in expected.values())
            outgoing = tuple(Transfer(donor, p, r) for p, r in zip(targets, rates, strict=True))
            receipt = Transfer(source, donor, credit / h)
            for kind, order in product(("reaction", "partition"), permutations(range(3))):
                # Present the same credit first on one path and last on the other.
                debits = tuple(outgoing[i] for i in order)
                amounts = initial.copy()
                refusal = result = None
                try:
                    if kind == "partition":
                        result = redistribute(amounts, (*debits, receipt), h)
                    else:
                        result = carry(
                            Network(1, ()),
                            h,
                            volume=(1.0,),
                            layered=(False,),
                            species=species,
                            amount=amounts,
                            discharge=(),
                            source=(0.0,),
                            cap=1.0,
                            reaction=lambda *_args, ts=(receipt, *debits): ts,
                        ).amount
                except ValueError as exc:
                    refusal = str(exc)
                unchanged = amounts == initial
                guard = result is not None if left >= 0 else "gross debit" in (refusal or "")
                endpoint = None
                if left >= 0 and result is not None:
                    endpoint = result == expected
                yield dict(
                    case=kind,
                    stock_hex=stock.hex(),
                    tick_hex=tick.hex(),
                    step_s=h,
                    credit_ticks=credit_ticks,
                    outgoing_ticks=units,
                    order=order,
                    gross_excess_ticks=excess,
                    expected_donor_hex=float(expected[donor]).hex() if left >= 0 else None,
                    returned_donor_hex=result[donor].hex() if result is not None else None,
                    refused=refusal,
                    input_unchanged=unchanged,
                    guard_ok=guard,
                    all_pools_exact=endpoint,
                    passed=unchanged and guard and (left < 0 or endpoint is True),
                )


def counterflow():
    """Two well-mixed ends, one second, 8 pL each. Compare gross packets.

    Supply net flow and equivalent symmetric exchange to the transport
    stage. The reference uses the two separate withdrawals directly.
    This does not simulate a velocity profile or solve for the rates.
    """
    from cells.models.tube_network import Edge, Network
    from cells.models.tube_transport import Pool, carry

    x, y = Pool(0, "mixed", "X"), Pool(1, "mixed", "X")
    net = Network(2, (Edge(0, 1, 1.0),))
    over = math.nextafter(4.0, math.inf)
    forward = ((2, 0), (3, 1), (4, 2), (over, over - 2))
    both = ((0, 0), (2, 2), (4, 4), (over, over))
    flows = (*both, *forward, *((v, u) for u, v in forward))
    for (u, v), (a, b) in product(flows, ((0, 0), (1, 1), (2, 0), (1, 4))):
        initial = {x: 8.0 * a, y: 8.0 * b}
        permit = u <= 4 and v <= 4
        transfer = u * a - v * b
        actual = None
        expected = None
        if permit:
            expected = dict(
                amounts=[8 * a - transfer, 8 * b + transfer],
                volumes=[8 - u + v, 8 - v + u],
                signed=transfer,
                peak=max(u, v) / 8,
            )
        try:
            out = carry(
                net,
                1.0,
                volume=(8, 8),
                layered=(False, False),
                species=("X",),
                amount=initial,
                discharge=(u - v,),
                axial=(min(u, v),),
                source=(0, 0),
                cap=0.5,
            )
        except ValueError as err:
            if str(err) != "outgoing liquid and exchange exceed reserve":
                raise
        else:
            actual = dict(
                amounts=[out.amount[x], out.amount[y]],
                volumes=list(out.volume),
                signed=out.faces[0, "core", "X"] + out.faces[0, "rim", "X"],
                peak=out.max_debit,
            )
        # All accepted packets and balances in this fixture are exact dyadics.
        yield dict(
            outward_pL=[u, v],
            old_amol_per_pL=[a, b],
            expect_accept=permit,
            expected=expected,
            actual=actual,
            passed=actual == expected and initial == {x: 8 * a, y: 8 * b},
        )


def timing_allowance(data, power):
    """Certify a minimum common widening of the printed time intervals.

    Use exact decimal endpoints. Each lower bound uses two or three
    readings. It is sharp here only because the line attaining it also
    meets every other rectangle, which is checked below.
    """
    if power not in (1, 2):
        raise ValueError("expected length or squared diameter")
    boxes = []
    for row in data:
        x, dx, t, dt = (Fraction(str(v)) for v in row)
        assert 0 <= dx < x and 0 <= dt < t
        boxes.append((x, (x - dx) ** power, (x + dx) ** power, t - dt, t + dt))

    def candidate(selected):
        _, a, _, _, u = selected[0]
        if power == 1:
            # The upper chord of the flanking readings lies below the middle.
            _, _, m, low, _ = selected[1]
            _, z, _, _, v = selected[2]
            assert a < m < z
            slope = (v - u) / (z - a)
            extra = (low - u - slope * (m - a)) / 2
            offset = u + extra - slope * a
        else:
            # A nonnegative offset cannot make time / diameter² increase.
            _, _, z, low, _ = selected[1]
            assert a < z
            extra = (a * low - z * u) / (a + z)
            slope = (u + extra) / a
            offset = Fraction(0)
        return extra, slope, offset, [float(box[0]) for box in selected]

    extra, slope, offset, active = max(
        candidate(group) for group in combinations(boxes, 3 if power == 1 else 2)
    )
    assert extra > 0 and slope > 0 and offset >= 0
    for _, lo, hi, low_time, high_time in boxes:
        assert low_time - extra <= slope * hi + offset
        assert slope * lo + offset <= high_time + extra
    return dict(
        rows=len(boxes),
        active_dimensions=active,
        extra_minutes_exact=str(extra),
        extra_s=float(60 * extra),
        slope=str(slope),
        intercept_minutes=str(offset),
    )


def band_sensitivity(row):
    """Conditional half-area means in signed vertical plot pixels, one radius at a time."""
    center = row["center_px"]
    zero = Fraction(str(row["zero_row_px"]))
    nominal = row["nominal_radius_px"]
    low, high = row["trial_radius_range_px"]
    eps = row["trial_height_allowance_px"]
    half = Fraction(1, 2)
    assert 0 < low <= nominal <= high and eps >= 0
    result = {}
    for side, markers in row["markers"].items():
        points = [((x - center) ** 2, zero - y) for x, y in markers]
        assert points[0][0] == 0 and points[-1][0] < low**2
        assert all(p < q for (p, _), (q, _) in pairwise(points))
        # A marker enters the inner half at R² = 2r². Between consecutive
        # cuts, each clipped area width is affine in 1/R². Endpoints thus
        # suffice for extrema over a continuous interval of trial radii.
        cuts = {low**2, nominal**2, high**2}
        cuts.update(2 * r2 for r2, _ in points if low**2 < 2 * r2 < high**2)
        bands = {}
        for name, a, b in (("core", 0, half), ("rim", half, 1)):
            values = {}
            for square in sorted(cuts):
                knots = [(Fraction(r2, square), u) for r2, u in points] + [(1, 0)]
                width = lower = upper = Fraction(0)
                for (s, p), (t, q) in pairwise(knots):
                    # Clip the span at 1/2 but keep both original heights.
                    w = max(0, min(b, t) - max(a, s))
                    lower += w * min(p, q)
                    upper += w * max(p, q)
                    width += w
                assert width == half and lower <= upper
                values[square] = (lower / width, upper / width)
            u, v = values[nominal**2]
            bands[name] = dict(
                nominal_px=[float(u), float(v)],
                nominal_allowance_px=[float(u - eps), float(v + eps)],
                radius_and_allowance_px=[
                    float(min(pair[0] for pair in values.values()) - eps),
                    float(max(pair[1] for pair in values.values()) + eps),
                ],
            )
        result[side] = dict(
            markers=len(markers), radius_squared_breaks_px2=sorted(cuts), bands=bands
        )
    return {
        "scope": (
            "Fixed marker coordinates and no-slip wall. Neighbor ranges plus allowance. "
            "Both sides belong to one profile."
        ),
        "nominal_radius_px": nominal,
        "radius_range_px": [low, high],
        "allowance_px": eps,
        "sides": result,
    }


def bench():
    """Rescale published observations. No engine call or acceptance threshold."""
    path = Path(__file__).with_name("data") / "tube_observations.json"
    rows = {row["id"]: row for row in json.loads(path.read_text())["datasets"]}
    glass = rows["neuhaus2023_soda_glass@1"]
    tap = rows["brutin2003_silica_tap@1"]
    profile = rows["kloosterman2011_capillary@1"]
    latex = rows["rubio2026_latex@1"]
    capillary = rows["coughlin2026_capillary_decay@1"]
    parallel = rows["gong2012_parallel_membranes@1"]
    lengths = rows["beyer2014_capillary_lengths@1"]
    series = rows["kim2006_waveform@1"]
    vinyl = rows["sherwood2019_vinyl@1"]
    oscillation = rows["burgmann2009_oscillating@1"]
    standpipe = rows["francesio1993_standpipe@1"]
    column = rows["wietsma2008_packed_column@1"]
    # If the measured outlet volume also crossed R, Cauchy-Schwarz gives
    # an energy floor of R * time * mean(Q)^2. One kPa mL is one mJ.
    measured = series["collection_mL_per_min"]
    predicted = series["pressure_prediction_mL_per_min"]
    # An independent bore predicts the pressure/flow slope up to common factors.
    resistance = (glass["ct_diameter_um"] / glass["hydraulic_diameter_um"]) ** 4
    speed = (
        2 * (profile["nominal_uL_min"] * 1e9 / 60) / (math.pi * (profile["diameter_um"] / 2) ** 2)
    )
    p, v = latex["pressure_kPa"], latex["volume_mL"]
    # Ratios of plotted means. No pairing of individual calibrations or traces.
    ratios = [
        optical / hydro
        for optical, hydro in zip(
            capillary["optical_approx_Pa_s_per_uL"],
            capillary["hydrostatic_approx_Pa_s_per_uL"],
            strict=True,
        )
    ]
    # The paper inferred R from the discharge. Test scaling at common R
    # using the first reported time, without feeding that R back into RC.
    times = parallel["fitted_tau_s"]
    counts = parallel["parallel_pumps"]
    scaled = [times[0] * n / counts[0] for n in counts[1:]]
    # With identical chambers in parallel a common branch drag adds
    # a constant to tau. Only the first two reported times set this line.
    slope = (times[1] - times[0]) / (counts[1] - counts[0])
    third = times[0] + slope * (counts[2] - counts[0])
    # At fixed storage the 63% crossing time has the same length scaling
    # as tau for a single exponential. Use no reported hydraulic resistance.
    short, middle, long = lengths["length_mm"]
    t1, t2, t3 = lengths["t63_s_approx"]
    scale = (long - short) / (middle - short)
    t3_predicted = t1 + scale * (t2 - t1)
    radius = (1 + abs(scale) + abs(1 - scale)) * lengths["reading_allowance_s"]

    def chord(x, y):
        return y[1] - (y[0] + (y[2] - y[0]) * (x[1] - x[0]) / (x[2] - x[0]))

    # Sensitivity to independent extremes of the stated errors. The reference
    # volume comes from geometry, so also show the fixed-origin alternative.
    def span(fix_reference):
        residuals = []
        for signs in product((-1, 1), repeat=6):
            x = [
                value + sign * latex["pressure_uncertainty_kPa"]
                for value, sign in zip(p, signs[:3], strict=True)
            ]
            y = [
                value + sign * latex["volume_uncertainty_mL"]
                for value, sign in zip(v, signs[3:], strict=True)
            ]
            if fix_reference:
                x[0], y[0] = p[0], v[0]
            residuals.append(chord(x, y))
        return [min(residuals), max(residuals)]

    return {
        "scope": "Published values. Varying errors independently tests sensitivity.",
        "glass_resistance_over_prediction": resistance,
        "tap_diameter_um": tap["diameter_um"],
        "tap_resistance_over_prediction": [x / 64 for x in tap["darcy_f_Re"]],
        "profile_predicted_peak_mm_s": speed / 1000,
        "latex_secants_mL_per_kPa": [(v[i + 1] - v[i]) / (p[i + 1] - p[i]) for i in range(2)],
        "latex_middle_minus_chord_mL": chord(p, v),
        "latex_all_labels_varied_mL": span(False),
        "latex_reference_fixed_mL": span(True),
        "capillary_length_mm": capillary["capillary_length_mm"],
        "capillary_optical_over_steady_approx": ratios,
        "series_configurations": series["configurations"],
        "series_predicted_minus_collected_pct": [
            100 * (a - b) / b for a, b in zip(predicted, measured, strict=True)
        ],
        "series_work_floor_if_equal_volumes_mJ": [
            series["series_resistance_kPa_s_per_mL"] * series["collection_s"] * (q / 60) ** 2
            for q in measured
        ],
        "vinyl_step_vs_integration_pct": 100
        * (vinyl["step_fit_nL_per_mmHg_mm"] / vinyl["integration_nL_per_mmHg_mm"] - 1),
        "pulsatile_bands": band_sensitivity(rows["avrahami2016_pulsatile@1"]),
        "near_wall_lead_approx_cycles": oscillation["near_wall_lead_degrees_approx"] / 360,
        "pooled_calibration_ratio_uL_per_Pa": (
            capillary["static_uL_per_pixel"] / capillary["static_Pa_per_pixel"]
        ),
        "parallel_pumps_compared": counts[1:],
        "parallel_affine_third_s": third,
        "parallel_affine_observed_minus_predicted_s": times[2] - third,
        "long_capillary_predicted_t63_s": t3_predicted,
        "long_capillary_observed_minus_predicted_s": t3 - t3_predicted,
        "long_capillary_difference_reading_allowance_s": radius,
        "length_cm_timing": timing_allowance(standpipe["length_cm_and_half_time_min"], 1),
        "diameter_mm_timing": timing_allowance(standpipe["diameter_mm_and_half_time_min"], 2),
        # Equal standpipe and column areas. Convert the two reported mean
        # conductivities to equivalent times, not means of individual times.
        "column_equivalent_tau_s": {
            method: 60 * column["length_cm"] / k
            for method, k in column["conductivity_cm_per_min"].items()
        },
        "parallel_scaled_tau_s": scaled,
        "parallel_observed_minus_scaled_s": [
            t - t_ref for t, t_ref in zip(times[1:], scaled, strict=True)
        ],
    }


def coupled():
    """Step a compliant node, then carry two labels with a local conversion.

    h = 1/2, g = 2, wall load 1 and midpoint impedance 1/4, so the
    imposed port pressure 1 + 3q/4 produces inflow q. Read only old
    stocks in the hook. No fitted parameters enter these comparisons.
    """
    from cells.models.tube_network import Edge, Network, Wall
    from cells.models.tube_transport import Pool, Transfer, carry

    mixed, core, rim = (
        {s: Pool(i, layer, s) for s in "XY"} for i, layer in ((0, "mixed"), (1, "core"), (1, "rim"))
    )
    fixed = Pool(1, "fixed", "Y")
    old = {
        mixed["X"]: 16,
        core["X"]: 30,
        rim["X"]: 6,
        mixed["Y"]: 32,
        core["Y"]: 6,
        rim["Y"]: 18,
        fixed: 8,
    }
    # For each q, signed half-step amounts in amol in the physical
    # direction mixed -> layer, core -> rim, and outside -> mixed.
    packets = {
        -1: {"X": (-9 / 4, 0, 3 / 8, -1), "Y": (0, -1 / 4, -5 / 8, -2)},
        0: {"X": (-3 / 8, 1 / 8, 1 / 2, 0), "Y": (3 / 8, 1 / 8, -1 / 4, 0)},
        1: {"X": (3 / 8, 3 / 8, 9 / 8, 7 / 2), "Y": (15 / 8, 5 / 8, -1 / 8, 1)},
    }
    # At the old concentrations, the signed rates are 1, -3 and 3.
    changes = {core["X"]: -1 / 2, rim["X"]: 3 / 2, core["Y"]: 3 / 2, fixed: -5 / 2}
    reserve = 3 / 8
    for q, orient, flip, reverse, cap in product(
        packets, (1, -1), (False, True), (False, True), (reserve, math.nextafter(reserve, 0))
    ):
        case = f"q={q}, edge={orient}, flip={flip}, reverse={reverse}, cap={cap.hex()}"
        net = Network(2, (Edge(0, 1, 2) if orient == 1 else Edge(1, 0, 2),))
        pin = 1 + 3 * q / 4
        step = net.step(0.5, {1: Wall(12, 10, 2, drag=1 / 8)}, pressure={0: pin})
        state = old.copy()

        def hook(m, c, flip=flip, reverse=reverse):
            if m != old or len(c) != len(old):
                raise AssertionError("reaction did not see the old inventory")
            pairs = [(core["X"], fixed), (rim["X"], fixed), (fixed, core["Y"])]
            for a, b in reversed(pairs) if reverse else pairs:
                rate = c[a] - c[b]  # conductance of 1 pL/s
                yield Transfer(b, a, -rate) if flip else Transfer(a, b, rate)

        try:
            out = carry(
                net,
                0.5,
                volume=(8, 12),
                layered=(False, True),
                species=("X", "Y"),
                amount=state,
                discharge=step.flow.discharge,
                source=step.flow.source,
                stationary={fixed: 2},
                axial=(0.5,),
                radial=(0, 0.25),
                inlet={(0, "X"): 7, (0, "Y"): 2} if q > 0 else {},
                reaction=hook,
                cap=cap,
            )
        except ValueError as exc:
            if str(exc) != "gross debit exceeds reserve":
                raise
            yield dict(case=case, refusal=str(exc), passed=cap < reserve and state == old)
            continue
        v = 12 + q / 2
        actual = dict(
            q=orient * step.flow.discharge[0],
            rate=step.flow.rate[1],
            pressure=step.flow.pressure[1],
            volume=step.volume[1],
            mixed=out.volume[0],
            boundary=step.boundary_work,
            heat=step.liquid_heat,
            drag=step.wall_heat,
            store=step.stored_end,
            residual=step.residual,
            max_debit=out.max_debit,
        )
        ref = dict(
            q=q,
            rate=q,
            pressure=1 + q / 4,
            volume=v,
            mixed=8,
            boundary=pin * q / 2,
            heat=q * q / 4,
            drag=q * q / 16,
            store=(2 + q / 2) ** 2 / 4,
            residual=0,
            max_debit=reserve,
        )
        amount = {p: x + changes.get(p, 0) for p, x in old.items()}
        for s, (fc, fr, drift, port) in packets[q].items():
            for layer, x in (("core", fc), ("rim", fr)):
                actual[f"face {layer} {s}"] = orient * out.faces[0, layer, s]
                ref[f"face {layer} {s}"] = x
            actual[f"radial {s}"] = out.radial[core[s]]
            ref[f"radial {s}"] = drift
            amount[mixed[s]] += port - fc - fr
            amount[core[s]] += fc - drift
            amount[rim[s]] += fr + drift
        for p, x in amount.items():
            tag = f"{p.location} {p.species}"
            vol = 2 if p == fixed else (8 if p.node == 0 else v / 2)
            port = packets[q][p.species][-1] if p.node == 0 else 0
            for key, expected in (
                ("amount", x),
                ("concentration", x / vol),
                ("converted", changes.get(p, 0)),
                ("supplied", max(0, port)),
                ("removed", max(0, -port)),
            ):
                actual[f"{key} {tag}"] = getattr(out, key)[p]
                ref[f"{key} {tag}"] = expected
        row = compare(case, actual, ref)
        row["passed"] &= (
            state == old and cap == out.max_debit == reserve and out.volume[1] == step.volume[1]
        )
        yield row


def paired_case(labels, direction):
    """Two-loop bridge, two moving rests, one filling and one draining.

    The physical node order is inlet, A, B, outlet. Fixed port pressures
    are 4 and 1 Pa. The two wall equations reduce to p=25/8+u/4 and
    r=25/16+v/4. Kirchhoff then gives p=3, r=2, u=-1/2, v=7/4.
    Packet signs below follow these physical connections in either layout.
    """
    from cells.models.tube_network import Edge, Network, Wall
    from cells.models.tube_transport import Pool, Transfer, carry

    # tail, head, conductance, flow, core and rim packets over 1/2 s.
    links = (
        (0, 1, 1, 1, 3 / 4, 1 / 4),
        (0, 2, 1 / 2, 1, 3 / 4, 1 / 4),
        (1, 3, 1 / 4, 1 / 2, 3 / 4, 1 / 16),
        (2, 3, 1 / 4, 1 / 4, 9 / 32, 5 / 32),
        (1, 2, 1, 1, 3 / 2, 1 / 8),
    )
    top, a, b, bottom = labels
    signs = tuple(direction * (-1) ** i for i in range(len(links)))
    edges = []
    for sign, (i, j, g, *_) in zip(signs, links, strict=True):
        x, y = labels[i], labels[j]
        edges.append(Edge(x, y, g) if sign > 0 else Edge(y, x, g))
    net = Network(4, tuple(edges))
    walls = {
        a: Wall(16, 12, 2, drag=1 / 8, exterior=1 / 2, active=9 / 8, rest_end=14),
        b: Wall(12, 10, 2, drag=1 / 8, exterior=-1 / 4, active=9 / 16, rest_end=9),
    }
    step = net.step(0.5, walls, pressure={top: 4, bottom: 1})
    f = step.flow
    ac, ar, bc, br = (Pool(i, layer, "X") for i in (a, b) for layer in ("core", "rim"))
    ay, by = (Pool(i, "fixed", "Y") for i in (a, b))
    pools = (Pool(top, "mixed", "X"), ac, ar, ay, bc, br, by, Pool(bottom, "mixed", "X"))
    old = dict(zip(pools, (16, 32, 8, 4, 18, 30, 12, 10), strict=True))
    state = old.copy()

    def hook(m, c):
        if m != old:
            raise AssertionError("reaction received changed amounts")
        # Signed 1:1 exchange with fixed-volume stores. Conductance 1 pL/s.
        return (
            Transfer(ac, ay, c[ac] - c[ay]),
            Transfer(br, by, c[br] - c[by]),
        )

    volume = {top: 8, a: 16, b: 12, bottom: 10}
    out = carry(
        net,
        0.5,
        volume=tuple(volume[i] for i in range(4)),
        layered=tuple(i in walls for i in range(4)),
        species=("X",),
        amount=state,
        discharge=f.discharge,
        source=f.source,
        stationary={ay: 2, by: 2},
        inlet={(top, "X"): 3},
        reaction=hook,
    )
    # The final total 132+5/8 includes +3 amol at the inlet and -3/8
    # at the outlet. No external receipt is a local conversion.
    actual, target = {}, {}

    def read(tag, value, expected):
        actual[tag], target[tag] = value, expected

    for key, x in dict(
        boundary_work=29 / 8,
        exterior_work=11 / 32,
        active_work=-27 / 128,
        rest_work=-45 / 32,
        stored_start=5,
        stored_end=1157 / 256,
        liquid_heat=21 / 8,
        wall_heat=53 / 256,
        residual=0,
    ).items():
        read(key, getattr(step, key), x)
    for j, node in enumerate(labels):
        read(f"p {j}", f.pressure[node], 4 - j)
        read(f"rate {j}", f.rate[node], (0, -1 / 2, 7 / 4, 0)[j])
        read(f"port {j}", f.source[node], (2, 0, 0, -3 / 4)[j])
        read(f"v {j}", out.volume[node], (8, 63 / 4, 103 / 8, 10)[j])
    for j, (_, _, _, q, core, rim) in enumerate(links):
        read(f"q {j}", signs[j] * f.discharge[j], q)
        read(f"core {j}", signs[j] * out.faces[j, "core", "X"], core)
        read(f"rim {j}", signs[j] * out.faces[j, "rim", "X"], rim)
    read("A radial", out.radial[ac], -1 / 16)
    read("B radial", out.radial[bc], 21 / 32)
    amounts = (17, 473 / 16, 8, 5, 309 / 16, 251 / 8, 23 / 2, 87 / 8)
    volumes = (8, 63 / 8, 63 / 8, 2, 103 / 16, 103 / 16, 2, 10)
    for j, (pool, n, v) in enumerate(zip(pools, amounts, volumes, strict=True)):
        read(f"amount {j}", out.amount[pool], n)
        read(f"c {j}", out.concentration[pool], n / v)
        read(f"converted {j}", out.converted[pool], (0, -1, 0, 1, 0, 1 / 2, -1 / 2, 0)[j])
        read(f"in {j}", out.supplied[pool], 3 if j == 0 else 0)
        read(f"out {j}", out.removed[pool], 3 / 8 if j == 7 else 0)
    read("total", math.fsum(out.amount.values()), 132 + 5 / 8)
    read("debit", out.max_debit, 1 / 8)
    row = compare(f"labels={labels}, direction={direction}", actual, target)
    row["passed"] &= state == old and all(out.volume[i] == step.volume[i] for i in walls)
    return row


def paired():
    for labels, direction in product(permutations(range(4)), (1, -1)):
        yield paired_case(labels, direction)


def signed_inputs():
    """Integer faces and ports must have the same direction as their real values."""
    import numpy as np

    from cells.models.tube_network import Edge, Network
    from cells.models.tube_transport import Pool, carry

    link = Network(2, (Edge(0, 1, 1),))
    for bits, kind, split in product(
        (8, 16, 32, 64), ("positive", "reverse", "port"), product((False, True), repeat=2)
    ):
        unit = 1 if kind == "positive" else 1 << (bits - 1)
        q = {"positive": unit, "reverse": -unit, "port": 0}[kind]
        s = -unit if kind == "port" else 0
        v = 4 * unit
        # Manufacture expectations with Python ints, before packing the inputs.
        expected = (v - q + s, v + q - s)
        face = np.dtype(f"uint{bits}" if q > 0 else f"int{bits}").type(q)
        source = (np.dtype(f"int{bits}").type(s), -s)
        stocks = {}
        for node, layers in enumerate(split):
            for layer in ("core", "rim") if layers else ("mixed",):
                mass = v // (2 if layers else 1)
                stocks[Pool(node, layer, "X")] = np.uint8(mass) if unit == 1 else float(mass)
        case = f"{bits}-bit {kind} layers={split}"
        initial = stocks.copy()
        try:
            with np.errstate(over="raise", invalid="raise"):
                out = carry(
                    link,
                    1,
                    volume=(v, v),
                    layered=split,
                    species=("X",),
                    amount=stocks,
                    discharge=(face,),
                    source=source,
                    inlet={(1, "X"): 1} if s else {},
                )
        except (ValueError, ArithmeticError) as error:
            yield dict(case=case, error=str(error), passed=False)
            continue
        faces = [out.faces[0, layer, "X"] for layer in ("core", "rim")]
        reference = [3 * q / 4, q / 4]
        yield dict(
            case=case,
            volumes=out.volume,
            expected=expected,
            faces=faces,
            expected_faces=reference,
            passed=out.volume == expected
            and stocks == initial
            and faces == reference
            and all(
                out.amount[p] == expected[p.node] / (2 if split[p.node] else 1)
                and out.concentration[p] == 1
                for p in stocks
            )
            and sum(out.supplied.values()) == sum(out.removed.values()) == -s,
        )


def conditioning(*, advance=None):
    """Separate a rounded-packet check from a uniform-concentration stress test."""
    from cells.models.tube_network import Network
    from cells.models.tube_transport import Pool, carry

    if advance is None:
        advance = carry
    pool = Pool(0, "mixed", "X")
    for k, cap in product((1, 3, 4, 20, 40, 51, 52, 53), (0.9, 1.0)):
        remaining = Fraction(1, 2**k)
        withdraw = 1 - remaining
        # Each layer fraction is rounded separately, even for a mixed chamber.
        sent = sum(Fraction(float(share * withdraw / 4)) for share in (3, 1))
        target = float(1 - sent)
        allow = sent <= Fraction(cap)
        row = dict(
            case=f"remaining=2^-{k} cap={cap}",
            volume_pL=float(remaining),
            nominal_uM=1,
            packet_residual_amol=str(withdraw - sent),
            admissible=allow,
        )
        try:
            out = advance(
                Network(1, ()),
                1,
                volume=(1,),
                layered=(False,),
                species=("X",),
                amount={pool: 1},
                discharge=(),
                source=(-float(withdraw),),
                **({} if cap == 0.9 else {"cap": cap}),
            )
        except ValueError as error:
            yield dict(row, refusal=str(error), passed=not allow and "reserve" in str(error))
            continue
        balance = (
            out.amount[pool] == target
            and out.volume[0] == remaining
            and out.removed[pool] == float(sent)
        )
        concentration = out.concentration[pool]
        uniform = math.isclose(concentration, 1, rel_tol=2e-13, abs_tol=2e-14)
        yield dict(
            row,
            amount_amol=out.amount[pool],
            concentration_uM=concentration,
            packet_balance=balance,
            uniform=uniform,
            passed=allow and balance and uniform,
        )


def split_packets(*, advance=None):
    """One internal edge. Compare both ends before taking the ratio.

    Reusing the actual two face values tests consistency. The physical
    reference uses exact c*q and exact end volumes. Controls retain the
    product tails on both sides, or round one unsplit product instead.
    """
    from cells.models.tube_network import Edge, Network
    from cells.models.tube_transport import Pool, carry

    if advance is None:
        advance = carry
    net = Network(2, (Edge(0, 1, 1.0),))
    pools = (Pool(0, "mixed", "X"), Pool(1, "mixed", "X"))
    for sign, c, ticks in product((1, -1), (1.0, 1.5, 2.5), (2**50, 8, 4, 3, 2, 1)):
        left = Fraction(ticks, 2**53)
        q = float(1 - left)
        donor, receiver = pools[::sign]
        out = advance(
            net,
            1.0,
            volume=(1.0, 1.0),
            layered=(False, False),
            species=("X",),
            amount=dict.fromkeys(pools, c),
            discharge=(sign * q,),
            source=(0.0, 0.0),
            cap=1.0,
        )
        exact = Fraction(c) * (1 - left)
        tails = []
        faces = []
        for layer, share in (("core", 0.75), ("rim", 0.25)):
            faces.append(sign * out.faces[0, layer, "X"])
            volume = share * q
            # In this grid the product of the small volume tail and c
            # is representable. Check each expansion with exact rationals.
            high = volume * c
            tail = math.fma(share, q, -volume) * c
            parts = (high, math.fma(volume, c, -high), tail)
            if sum(map(Fraction, parts)) != Fraction(share) * exact:
                raise ArithmeticError("inexact packet expansion")
            tails.extend(parts)
        sent = sum(map(Fraction, faces))
        targets = [float(Fraction(c) + side * exact) for side in (-1, 1)]
        paired = [math.fsum([c, *(side * p for p in tails)]) for side in (-1, 1)]
        actual = [out.amount[p] for p in (donor, receiver)]
        volumes = [out.volume[p.node] for p in (donor, receiver)]
        if paired != targets or volumes != [float(left), float(2 - left)]:
            raise ArithmeticError("unexpected paired settlement or volume")
        reported = [out.concentration[p] for p in (donor, receiver)]
        ratios = [a / v for a, v in zip(actual, volumes, strict=True)]
        control = [a / v for a, v in zip(paired, volumes, strict=True)]
        uniform = all(math.isclose(x, c, rel_tol=2e-13, abs_tol=2e-14) for x in ratios)
        if not all(math.isclose(x, c, rel_tol=2e-13, abs_tol=2e-14) for x in control):
            raise ArithmeticError("paired control failed")
        yield dict(
            case=f"direction={sign} c={c} remaining={ticks}*2^-53",
            volume_pL=volumes,
            nominal_uM=c,
            donor_uM=out.concentration[donor],
            receiver_uM=out.concentration[receiver],
            amount_amol=actual,
            reference_amol=targets,
            packet_residual_amol=str(exact - sent),
            matches_faces=actual == [float(Fraction(c) + side * sent) for side in (-1, 1)],
            single_product_uM=math.fsum((c, -q * c)) / float(left),
            paired_uM=control,
            readout_matches_amount=reported == ratios,
            passed=uniform and reported == ratios,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = {
        "pressure": pressure,
        "solvability": solvability,
        "bridge": bridge,
        "carriage": carriage,
        "gradients": gradients,
        "pulse": pulse,
        "pins": pin_checks,
        "walls": wall_checks,
        "endpoints": endpoints,
        "wall-bounds": wall_bounds,
        "debits": debit_checks,
        "cycle": cycles,
        "loads": load_decays,
        "products": product_checks,
        "remainders": remainder_checks,
        "counterflow": counterflow,
        "coupled": coupled,
        "paired": paired,
        "signed": signed_inputs,
        "conditioning": conditioning,
        "split": split_packets,
    }
    parser.add_argument("section", choices=(*cases, "bench"))
    section = parser.parse_args().section
    if section == "bench":
        print(json.dumps(bench(), indent=2, allow_nan=False))
        return 0
    try:
        rows = list(cases[section]())
    except ModuleNotFoundError as exc:
        if exc.name not in {"cells.models.tube_network", "cells.models.tube_transport"}:
            raise
        parser.error("this section needs the FR-67 host kernels on PYTHONPATH")
    passed = sum(row["passed"] for row in rows)
    print(
        json.dumps(
            dict(section=section, passed=passed, total=len(rows), rows=rows),
            indent=2,
            allow_nan=False,
        )
    )
    return int(passed != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
