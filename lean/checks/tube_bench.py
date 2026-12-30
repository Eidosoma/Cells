"""FR-67 bench scales and separate numerical controls.

Run 'reference' with no Cells import. 'host' and 'sealed' need the FR-67 host modules.
Only numerical controls have pass rules. The extra stocks, cap, step, tracer,
reference pressure and unit choices in these controls are not measurements.
"""

import argparse
import json
import math
from fractions import Fraction as Q
from pathlib import Path

from tube_network import bench, compare

DATA = Path(__file__).with_name("data") / "tube_observations.json"


def exchange_rates(db):
    """Use decimal paper values before converting m³/s to pL/s."""
    pipe = db["beckett2011_exchange@1"]
    center = Q(str(pipe["phase_rate_m3_s"])) * 10**15
    width = Q(pipe["relative_error_pct"], 100) * center
    return center - width, center, center + width


def schedule(db):
    """Representative RC products from cohort summaries, not paired fits."""
    rows = db["coughlin2026_capillary_decay@1"]
    c = rows["static_uL_per_pixel"] / rows["static_Pa_per_pixel"]
    for length, r, optical in zip(
        rows["capillary_length_mm"],
        rows["hydrostatic_approx_Pa_s_per_uL"],
        rows["optical_approx_Pa_s_per_uL"],
        strict=True,
    ):
        yield length, c, r, optical


def bounds(n):
    """One physical time constant in n equal midpoint steps."""
    x2 = Q(1, 4 * n**2)
    return float(x2 / 3), float(x2 / (3 * (1 - x2)))


def reference(db):
    measured = bench()
    tank = db["jamadarkhani2025_tank@1"]
    low, center, high = exchange_rates(db)
    # A lower limit at exact zero net. The upper endpoint on the measured
    # phase is not an upper bound on gross discharge.
    return dict(
        scope="Readouts at published scales. No engine evaluation or empirical score.",
        glass_R_over_prediction=measured["glass_resistance_over_prediction"],
        tap_R_over_prediction=measured["tap_resistance_over_prediction"],
        latex_middle_minus_chord_mL=measured["latex_middle_minus_chord_mL"],
        peak_mm_s=measured["profile_predicted_peak_mm_s"],
        capillaries=[
            dict(
                length_mm=length,
                pooled_RC_s=c * r,
                optical_over_steady=optical / r,
            )
            for length, c, r, optical in schedule(db)
        ],
        phase=dict(
            phase_interval_pL_s=[float(low), float(high)],
            reported_pL_s=float(center),
            gross_floor_at_zero_net_pL_s=float(low),
            assumed_interval_s=1,
            assumed_cap=0.5,
            necessary_stock_each_pL=float(2 * low),
        ),
        tank=dict(
            measured_outlet_L=tank["outlet_L"],
            predefined_minus_meter_L=tank["predefined_L"] - tank["outlet_L"],
            dynamic_minus_meter_L=tank["dynamic_L"] - tank["outlet_L"],
        ),
    )


def bores(db):
    from cells.models.tube_network import Edge, Network

    glass = db["neuhaus2023_soda_glass@1"]
    tap = db["brutin2003_silica_tap@1"]
    # In the reduced resistance f_D Re all three trial scales cancel.
    length, mu, pressure = 0.2, 1e-3, 1.0
    cases = [("CT glass", glass["ct_diameter_um"])]
    cases.extend(("tap", d) for d in tap["diameter_um"])
    for name, diameter in cases:
        d = diameter * 1e-6
        edge = Edge.tube(0, 1, radius_m=d / 2, length_m=length, viscosity_pa_s=mu)
        flow = Network(2, (edge,)).steady(pressure={0: pressure, 1: 0})
        speed = flow.discharge[0] * 1e-15 / (math.pi * d**2 / 4)
        reduced = 2 * pressure * d**2 / (mu * length * speed)
        yield compare(f"{name} {diameter} um", dict(f_Re=reduced), dict(f_Re=64))


def wall(db):
    from cells.models.tube_network import Edge, Network, Wall

    latex = db["rubio2026_latex@1"]
    p, v = latex["pressure_kPa"], latex["volume_mL"]
    compliance = (v[2] - v[0]) * 1e9 / ((p[2] - p[0]) * 1000)
    # Isolate a wall at the observed middle volume. Compare the pressure
    # with the line through both endpoints, independently in kPa and mL.
    w = Wall(v[1] * 1e9, v[0] * 1e9, compliance)
    # Static pressure is independent of h. A separate section tests the
    # unshifted rate certificate at one second and around its cutoff.
    step = Network(1, ()).step(16384, {0: w})
    line = p[0] + (v[1] - v[0]) * (p[2] - p[0]) / (v[2] - v[0])
    yield compare(
        "latex static",
        dict(kPa=p[0] + step.flow.pressure[0] / 1000, rate=step.flow.rate[0]),
        dict(kPa=line, rate=0),
    )
    for length, c, r, _ in schedule(db):
        # One Pa initial excess. Choose a small positive reference volume.
        # Convert both hydraulic inputs before the solve (1 µL = 10^6 pL).
        net = Network(2, (Edge(1, 0, 1e6 / r),))
        storage = 1e6 * c
        rest = storage
        for n in (1, 2, 8, 32):
            vol = rest + storage
            heat = []
            for _ in range(n):
                step = net.step(c * r / n, {1: Wall(vol, rest, storage)}, pressure={0: 0})
                vol = step.volume[1]
                heat.append(step.liquid_heat)
            fraction = (vol - rest) / storage
            target = float(Q(2 * n - 1, 2 * n + 1) ** n)
            row = compare(
                f"{length} mm {n} steps",
                dict(remaining=fraction, heat_fraction=math.fsum(heat) / (storage / 2)),
                dict(remaining=target, heat_fraction=1 - target**2),
            )
            lower, upper = bounds(n)
            excess = -math.log(fraction) - 1 if fraction > 0 else None
            row["relative_rate_excess"] = excess
            row["strict_bounds"] = [lower, upper]
            row["passed"] &= excess is not None and lower < excess < upper
            yield row


def layers(db):
    from cells.models.tube_network import Edge, Network
    from cells.models.tube_transport import Pool, carry

    # Supply one second at the nominal pump rate, uniform 1 µM tracer.
    # The published peak speed does not fix the two layer discharges.
    record = db["kloosterman2011_capillary@1"]
    q = Q(record["nominal_uL_min"] * 10**6, 60)
    for sign in (1, -1):
        keys = (Pool(0, "mixed", "X"), Pool(1, "core", "X"), Pool(1, "rim", "X"))
        volume = 1e6
        out = carry(
            Network(2, (Edge(0, 1, 1.0),)),
            1.0,
            volume=(volume, volume),
            layered=(False, True),
            species=("X",),
            discharge=(sign * float(q),),
            source=(0, 0),
            amount=dict(zip(keys, (volume, volume / 2, volume / 2), strict=True)),
        )
        yield compare(
            f"layered nominal flow {sign}",
            dict(
                core=out.faces[0, "core", "X"],
                rim=out.faces[0, "rim", "X"],
                cross=out.radial[keys[1]],
            ),
            dict(core=float(sign * q * 3 / 4), rim=float(sign * q / 4), cross=float(sign * q / 4)),
        )


def debits(db):
    """At each measured phase scale, vary the gross rate or the old stock."""
    from cells.models.tube_network import Edge, Network
    from cells.models.tube_transport import Pool, carry

    net = Network(2, (Edge(0, 1, 1.0),))
    a, b = Pool(0, "mixed", "X"), Pool(1, "mixed", "X")
    for phase in exchange_rates(db):
        exact = float(2 * phase)
        assert Q(exact) == 2 * phase
        for side in (0, 1):
            # At zero net and reported phase rate m, both gross withdrawals
            # may be m or m plus an unresolved return. Check the adjacent
            # stocks at m, then the smallest larger rate with the same net.
            for change in ("below", "equal", "above", "return"):
                stock = [exact, exact]
                rate = float(phase)
                if change == "return":
                    rate = math.nextafter(rate, math.inf)
                    if side:
                        continue  # equal stocks, one such test suffices
                elif change != "equal":
                    stock[side] = math.nextafter(exact, 0 if change == "below" else math.inf)
                elif side:
                    continue
                expected = all(2 * Q(rate) <= Q(v) for v in stock)
                for tag in (0, 1):
                    amounts = {a: tag * stock[0], b: 0.0}
                    before = amounts.copy()
                    received = None
                    try:
                        out = carry(
                            net,
                            1.0,
                            volume=tuple(stock),
                            layered=(False, False),
                            species=("X",),
                            amount=amounts,
                            discharge=(0,),
                            axial=(rate,),
                            source=(0, 0),
                            cap=0.5,
                        )
                    except ValueError as error:
                        if str(error) != "outgoing liquid and exchange exceed reserve":
                            raise
                        admitted = False
                    else:
                        admitted = True
                        received = out.amount[b]
                    passed = amounts == before and admitted == expected
                    if admitted:
                        passed &= list(out.volume) == stock and received == tag * rate
                        passed &= out.amount[a] == float(Q(before[a]) - tag * Q(rate))
                    yield dict(
                        case=f"phase {phase}, side {side}, {change}, tracer {tag}",
                        stock_pL=stock,
                        rate_pL_s=rate,
                        expected=expected,
                        actual=admitted,
                        received_amol=received,
                        passed=passed,
                    )


def sealed(db):
    """The sole wall has rate zero by balance. Require the step to resolve it."""
    from cells.models.tube_network import Edge, Network, Wall

    latex = db["rubio2026_latex@1"]
    p = [Q(str(x)) * 1000 for x in latex["pressure_kPa"]]
    v = [Q(str(x)) * 10**9 for x in latex["volume_mL"]]
    c = (v[2] - v[0]) / (p[2] - p[0])
    target = (v[1] - v[0]) / c
    defect = 2 * c * abs(Q(float(target)) - target)
    threshold = defect / Q(1e-10)
    # Bracket the exact threshold by adjacent binary64 steps, checking
    # comparisons as fractions, including the stored tolerance.
    above = float(threshold)
    if Q(above) < threshold:
        above = math.nextafter(above, math.inf)
    below = math.nextafter(above, 0)
    assert Q(below) < threshold <= Q(above)
    for size in (1, 3):
        net = Network(size, tuple(Edge(i, i + 1, 1.0) for i in range(size - 1)))
        j = size // 2
        # One synthetic control shifts the initial volume from 58.7 to
        # 58.9 mL so the pressure is an exact 12000 Pa at the same C.
        for vol, h in [(v[1], t) for t in (1.0, below, above)] + [(v[0] + 12000 * c, 1.0)]:
            w = Wall(float(vol), float(v[0]), float(c))
            exact = (vol - v[0]) / c
            error = 2 * c * abs(Q(float(exact)) - exact) / Q(h)
            issue = None
            try:
                step = net.step(h, {j: w})
            except ValueError as exc:
                if str(exc) != "unresolved wall pressure balance":
                    raise
                issue = str(exc)
                actual = None
            else:
                actual = dict(
                    rate=step.flow.rate[j],
                    volume=step.volume[j],
                    pressure=step.flow.pressure[j],
                    liquid=step.liquid_heat,
                )
            expected = dict(rate=0, volume=float(vol), pressure=float(exact), liquid=0)
            yield dict(
                case=f"sealed {size} nodes, {vol} pL, {h} s",
                expected=expected,
                actual=actual,
                refusal=issue,
                exact_pressure_Pa=str(exact),
                rate_interval_width_pL_s=float(error),
                separate_interval_resolves=error <= Q(1e-10),
                passed=actual == expected,
            )

    # Controls for any sharper solver. A pressure port or a second wall
    # invalidates the inference of zero rate. A dry wall must still fail.
    pair = Network(2, (Edge(0, 1, 1.0),))
    w = Wall(2, 1, 1)
    pin = pair.step(2, {0: w}, pressure={1: 0.0})
    yield compare("pressure port", dict(u=pin.flow.rate[0]), dict(u=-0.5))
    two = pair.step(2, {0: w, 1: Wall(1, 1, 1)})
    a, b = two.flow.rate
    yield compare("two walls", dict(a=a, b=b), dict(a=-1 / 3, b=1 / 3))
    solo = Network(1, ())
    fed = solo.step(2, {0: w}, injection=(1.0,))
    yield compare("injection", dict(u=fed.flow.rate[0], v=fed.volume[0]), dict(u=1, v=4))
    try:
        solo.step(2, {0: w}, injection=(-1.0,))
    except ValueError as exc:
        if str(exc) != "depleted volume":
            raise
        refused = True
    else:
        refused = False
    yield dict(case="dry", expected=True, actual=refused, passed=refused)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=("reference", "host", "sealed"))
    section = parser.parse_args().section
    db = {r["id"]: r for r in json.loads(DATA.read_text())["datasets"]}
    if section == "reference":
        result = reference(db)
        failed = False
    else:
        try:
            groups = (sealed,) if section == "sealed" else (bores, wall, layers, debits)
            rows = [row for group in groups for row in group(db)]
        except ModuleNotFoundError as exc:
            if exc.name not in {"cells.models.tube_network", "cells.models.tube_transport"}:
                raise
            parser.error("this section needs the FR-67 host kernels on PYTHONPATH")
        passed = sum(r["passed"] for r in rows)
        result = dict(
            scope="Numerical controls only. No pass rule on an experimental observation.",
            passed=passed,
            total=len(rows),
            rows=rows,
        )
        failed = passed != len(rows)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
