"""FR-67 host kernels. Analytic cases and invalid trials, no compiled worlds."""

from dataclasses import replace
from fractions import Fraction
from itertools import permutations
from math import exp, fsum, inf, nextafter, pi

import numpy as np
import pytest

from cells.models.tube_network import Edge, Network, Wall
from cells.models.tube_transport import Pool, Transfer, carry, redistribute

approx = pytest.approx


def test_tube_and_two_loops_with_pressure_shift_and_orientation():
    link = Edge.tube(0, 1, radius_m=1e-5, length_m=1e-3, viscosity_pa_s=0.001)
    # Resistance = 0.8/pi Pa s/pL. Boundary pressure work pays edge heat.
    f = Network(2, (link,)).steady(pressure={0: 1.0, 1: 3.0})
    assert f.discharge == approx((-2.5 * pi,))
    assert f.heat_rate == approx(5 * pi)
    # The discharge squared underflows before division by conductance.
    small = Network(2, (Edge(0, 1, 2.0**-1000),)).steady(pressure={0: 2.0**450, 1: 0})
    assert small.heat_rate == 2.0**-100
    assert f.source == approx((-2.5 * pi, 2.5 * pi))
    # Bridge. Middle pressures 4 and 3 solve 5a-2b=14 and 5b-2a=7.
    links = (Edge(0, 1, 1), Edge(0, 2, 0.5), Edge(1, 3, 0.5), Edge(2, 3, 1), Edge(1, 2, 1))
    for sign in (-1, 1):
        edges = links if sign == 1 else tuple(Edge(e.head, e.tail, e.conductance) for e in links)
        for offset in (0.0, 8.0):
            f = Network(4, edges).steady(pressure={0: offset + 7, 3: offset})
            assert f.pressure == approx(tuple(offset + p for p in (7, 4, 3, 0)))
            assert f.discharge == approx(tuple(sign * q for q in (3, 2, 2, 3, 1)))
            assert f.rate == approx((0,) * 4)
            assert f.source == approx((5, 0, 0, -5))
            assert f.heat_rate == approx(35)


def test_components_parallel_edges_gauges_and_unbalanced_injection():
    net = Network(5, (Edge(0, 1, 2), Edge(0, 1, 1), Edge(2, 3, 4)))
    f = net.steady(injection=(3, -3, -8, 8, 0))
    assert f.gauges == (0, 2, 4)
    assert f.pressure == approx((0, -1, 0, 2, 0))
    assert f.discharge == approx((2, 1, -8))
    with pytest.raises(ValueError, match="unbalanced"):
        net.steady(injection=(3, 0, -3, 0, 0))
    with pytest.raises(ValueError, match="cannot prescribe"):
        net.steady(pressure={0: 1}, injection=(1, 0, 0, 0, 0))


def test_relaxation_and_boundary_work():
    net = Network(2, (Edge(0, 1, 2.0),))
    errors = []
    for n in (4, 8, 16):
        v = 16.0
        for _ in range(n):
            # v_rest=10, C=2, fixed port at 1 Pa, tau=C/g=1 s.
            step = net.step(1 / n, {1: Wall(v, 10, 2)}, pressure={0: 1.0})
            assert step.boundary_work == approx(step.volume[1] - v)
            assert abs(step.residual) < 1e-12
            v = step.volume[1]
        errors.append(abs(v - (12 + 4 * exp(-1))))
    assert errors[0] > 3.9 * errors[1] > 3.9**2 * errors[2]

    # The squared displacement rounds to zero, but E = (V-R)^2/(2*C) is finite.
    tiny = Wall(2.0**-537, 2.0**-538, 2.0**-1074)
    static = Network(1, ()).step(2.0**-1073, {0: tiny})
    assert static.stored_start == static.stored_end == 0.125

    # The isolated component 0--1--2 has one compliant owner and no
    # source. The exact static pressure is 320000/27 Pa. Evaluating its
    # rounded value in the wall law alone misses zero by 9.09e-7 pL/s.
    isolated = Network(5, (Edge(0, 1, 1), Edge(1, 2, 1), Edge(3, 4, 1)))
    soft = Wall(58_700_000_000, 42_700_000_000, 1_350_000)
    step = isolated.step(1.0, {1: soft}, pressure={3: 2, 4: 0})
    assert step.flow.pressure[:3] == (320000 / 27,) * 3
    assert step.flow.rate[:3] == (0.0,) * 3
    assert step.flow.discharge == (0.0, 0.0, 2.0)
    assert step.volume[1] == soft.volume
    assert step.liquid_heat == 4.0 and step.residual == 0.0


def test_reversal_work_and_restart():
    net = Network(3, (Edge(0, 1, 1), Edge(1, 2, 2)))
    walls = {
        0: Wall(20, 20, 4, exterior=1),
        1: Wall(8, 8, 2, drag=3, active=1),
        2: Wall(16, 16, 3, exterior=1),
    }

    def run(walls, targets):
        steps = []
        for target in targets:
            walls[1] = replace(walls[1], rest_end=target)
            step = net.step(0.25, walls)
            assert fsum(step.volume.values()) == approx(44)
            q, r = step.flow.discharge
            assert step.volume[1] - walls[1].volume == approx(0.25 * (q - r))
            assert step.wall_heat == approx(0.75 * (q - r) ** 2)
            assert step.liquid_heat == approx(0.25 * (q * q + r * r / 2))
            assert abs(step.residual) < 2e-13
            steps.append(step)
            walls = {i: replace(w, volume=step.volume[i], rest=w.target) for i, w in walls.items()}
        return steps, walls

    targets = (10, 8, 6, 8) * 3
    a, s = run(walls.copy(), targets[:5])
    b, end = run(s, targets[5:])
    assert run(walls, targets) == (a + b, end)
    assert {x.flow.discharge[0] > 0 for x in a + b} == {True, False}
    assert any(abs(x.rest_work) > 0 for x in a + b)
    assert any(abs(x.active_work) > 0 for x in a + b)
    # Dict-order-invariant wall ledger sums under large cancelling loads.
    cancel = {
        0: Wall(10, 10, 0.5, exterior=2.0**52),
        1: Wall(10, 10, 0.5, exterior=0.25),
        2: Wall(10, 10, 0.5, exterior=-(2.0**52)),
    }
    cancel_steps = [
        Network(3, ()).step(1.0, {i: cancel[i] for i in order}, injection=(1.0, 1.0, 1.0))
        for order in permutations(range(3))
    ]
    assert all(
        x == cancel_steps[0] and x.exterior_work == -0.25 and x.residual == 0.0
        for x in cancel_steps
    )
    # Wall-only component shift uses smallest-magnitude base, invariant to node relabeling.
    w_hi = Wall(8, 8, 1.0, exterior=1024.0)
    w_lo = Wall(8, 8, 2.0**44, active=2.0**-44)
    relabel = [
        Network(2, (Edge(i, j, 2.0**-10),)).step(1.0, {i: w_hi, j: w_lo})
        for i, j in ((0, 1), (1, 0))
    ]
    assert relabel[0].flow.pressure[1] == approx(relabel[1].flow.pressure[0], rel=1e-13)
    assert relabel[0].volume[1] == approx(relabel[1].volume[0], rel=1e-13)


def test_signed_heterogeneous_transport_and_receiver_credits():
    net = Network(3, (Edge(0, 1, 1), Edge(1, 2, 1)))
    volume = (3.0, 2.0, 5.0)
    c = {
        Pool(i, location, s): x
        for i in range(3)
        for location in (("core", "rim") if i == 1 else ("mixed",))
        for s, x in (("x", 2.0), ("y", 7.0))
    }
    m = {p: x * volume[p.node] / (2 if p.node == 1 else 1) for p, x in c.items()}
    for sign in (1, -1):
        step = carry(
            net,
            0.1,
            volume=volume,
            layered=(False, True, False),
            species=("y", "x"),
            amount=m,
            discharge=(2 * sign, -sign),
            source=(0, 0, 0),
            radial=(0, 0.5, 0),
            axial=(0.2, 0.3),
        )
        assert step.concentration == approx(c)
        assert step.faces[0, "core", "y"] == approx(sign * 1.05)
        assert step.radial[Pool(1, "core", "x")] == approx(sign * 0.15)
        volume, m = step.volume, step.amount
    assert volume == approx((3.0, 2.0, 5.0))
    # Changing only the inlet composition tests a mixed holder, signed boundary and export.
    out = carry(
        net,
        0.1,
        volume=volume,
        layered=(False, True, False),
        species=("x", "y"),
        amount=m,
        discharge=(-1, -1),
        source=(-1, 0, 1),
        inlet={(2, "x"): 1.0, (2, "y"): 0.0},
    )
    assert out.amount[Pool(2, "mixed", "y")] == approx(34.3)
    assert out.supplied[Pool(2, "mixed", "x")] == approx(0.1)
    assert out.removed[Pool(0, "mixed", "y")] == approx(0.7)

    # A few steps suffice to expose a lost tick at one amol.
    line = Network(2, (Edge(0, 1, 1.0),))
    a, b = (Pool(i, "mixed", "x") for i in range(2))
    v, stock = (3.0, 3.0), {a: 1.0, b: 1.0}
    for sign in (1, 1, -1, -1):
        r = carry(
            line,
            2**-12,
            volume=v,
            amount=stock,
            layered=(False, False),
            species=("x",),
            discharge=(sign / 8,),
            source=(0.0, 0.0),
            exact_settlement=True,
        )
        moved = sum(map(Fraction, r.faces.values()))
        assert r.amount == {a: Fraction(stock[a]) - moved, b: Fraction(stock[b]) + moved}
        assert sum(r.amount.values()) == 2
        assert r.concentration == {a: 1 / 3, b: 1 / 3}
        v, stock = r.volume, r.amount
    assert stock == {a: 1, b: 1}


def test_diffusion_and_local_reaction():
    a, b, c = Pool(0, "mixed", "a"), Pool(1, "mixed", "a"), Pool(0, "wall", "b")
    net = Network(2, (Edge(1, 0, 2.0),))
    m = {a: 4.0, b: 2.0, c: 5.0}
    kw = dict(
        volume=(2.0, 4.0),
        layered=(False, False),
        species=("a",),
        amount=m,
        stationary={c: 10.0},
        discharge=(0,),
        source=(0, 0),
        axial=(0.4,),
    )
    base = carry(net, 0.5, **kw)
    assert base == carry(net, 0.5, **kw, reaction=lambda amounts, conc: ())
    assert base.amount == approx({a: 3.7, b: 2.3, c: 5.0})
    trial = carry(
        net, 0.5, **kw, reaction=lambda amounts, conc: [Transfer(c, a, conc[c] - conc[a])]
    )
    assert trial.amount == approx({a: 2.95, b: 2.3, c: 5.75})
    assert trial.converted[c] == approx(0.75)
    assert redistribute(trial.amount, [Transfer(c, a, 1.5)], 0.5) == approx(base.amount)
    with pytest.raises(ValueError, match="gross debit"):
        carry(
            net,
            0.5,
            **kw,
            reaction=lambda amounts, conc: [Transfer(a, c, 6.5), Transfer(c, a, 6.5)],
        )
    with pytest.raises(ValueError, match="local"):
        redistribute(m, [Transfer(a, b, 1.0)], 1.0)
    assert m == {a: 4.0, b: 2.0, c: 5.0}

    tick = 2**-54
    hidden = redistribute({a: 1.0, c: 1.0}, [Transfer(a, c, tick)], 1, exact_settlement=True)
    assert hidden == {a: 1 - Fraction(tick), c: 1 + Fraction(tick)}
    assert float(hidden[a]) == float(hidden[c]) == 1
    opts = kw | dict(
        amount={**hidden, b: 0.0}, axial=(0,), stationary={c: 3.0}, exact_settlement=True
    )

    def inspect(old, conc):
        assert type(old[c]) is float and old[c] == 1.0
        assert conc[c] == nextafter(1 / 3, inf)
        with pytest.raises(TypeError):
            old[a] = 0.0
        return [Transfer(c, a, tick)]

    r = carry(net, 1.0, **opts, reaction=inspect)
    assert r.amount == {a: 1, b: 0, c: 1}
    for cap in (0.75, 1.0):
        # A credit must never mask a debit above the unrounded reserve.
        with pytest.raises(ValueError, match="gross debit"):
            carry(
                net,
                1.0,
                **opts,
                cap=cap,
                reaction=lambda *_, q=cap: [Transfer(a, c, q), Transfer(c, a, q)],
            )
    assert opts["amount"][a] == 1 - Fraction(tick)
    with pytest.raises(ValueError, match="boolean"):
        redistribute(m, [], 1.0, exact_settlement=1)

    # Fraction can retain fixed-width numerator/denominator objects.
    # The reserve comparison and the stock sum need unbounded integers.
    for integer in (np.int64, np.uint64):
        big = 2**53 + 1
        assert redistribute({a: integer(big)}, [], 1, exact_settlement=True)[a] == big
        with pytest.raises(ValueError, match="gross debit"):
            redistribute(
                {a: integer(big + 2), c: 1}, [Transfer(a, c, big + 3)], 1, exact_settlement=True
            )
        x = Fraction(integer(5))
        small = 2**-62
        saved = redistribute({a: x, c: 1.0}, [Transfer(a, c, small)], 1, exact_settlement=True)
        assert saved[a] == 5 - Fraction(small) and sum(saved.values()) == 6
        stock = Fraction(integer(1), integer(683))
        rate = 0.0013177159590043927
        assert Fraction(rate) * 683 > Fraction(0.90)
        for exact in (False, True):
            with pytest.raises(ValueError, match="gross debit"):
                carry(
                    net,
                    1.0,
                    **(opts | dict(amount={a: stock, b: 0, c: 1}, exact_settlement=exact)),
                    reaction=lambda *_, q=rate: [Transfer(a, c, q)],
                )


def test_malformed_and_depleted_trials():
    for g in (0.0, -1.0, float("nan"), True, np.bool_(True)):
        with pytest.raises(ValueError):
            Network(2, (Edge(0, 1, g),))
    for radius, length, viscosity in (
        (1e100, 1.0, 1.0),
        (1e-100, 1.0, 1.0),
        (1e-5, 1e-308, 1e-308),
    ):
        with pytest.raises(ValueError):
            Edge.tube(0, 1, radius_m=radius, length_m=length, viscosity_pa_s=viscosity)
    one = Network(1, ())
    with pytest.raises(ValueError, match="depleted"):
        one.step(1.0, {0: Wall(1, 2, 1)}, injection=(-2.0,))
    with pytest.raises(ValueError, match="wall"):
        one.step(1.0, {0: Wall(1, 1, 1, drag=-1)})
    for wall, h in (
        (Wall(1.0, 1.0, 1.0), 0.0),
        (Wall(1.0, 1.0, 1e308), 1.0),
        # Drag can mask overflow of 2*C in both energy and rest work.
        (Wall(2.0**511, 1.0, 2.0**1023, drag=1.0, rest_end=2.0**511), 1.0),
        (Wall(1e308, 1e308, 1.0), 1.0),
        (Wall(1.0, 1.0, 1e-310), 1.0),
    ):
        with pytest.raises(ValueError, match="wall"):
            wall.reduction(h)
    with pytest.raises(ValueError):
        one.step(1.0, {0: Wall(1e200, 1.0, 1.0)})
    with pytest.raises(ValueError):
        one.step(True, {0: Wall(1, 1, 1)})
    with pytest.raises(ValueError):
        one.step(1.0, {0: Wall(1, 1, 1, active=False)})
    with pytest.raises(ValueError):
        one.steady(pressure={False: 1.0})
    # Empty in exact arithmetic even if the sparse solve returns a tiny positive volume.
    for active, drag, target in ((1.5, 0, 1), (2.5, 0.5, 2)):
        w = Wall(1, 1, 1, drag=drag, active=active, rest_end=target)
        for port in (0, 1):
            with pytest.raises(ValueError, match="volume"):
                Network(2, (Edge(0, 1, 1),)).step(1.0, {1 - port: w}, pressure={port: 0.0})
    a = Pool(0, "mixed", "a")
    b, c = Pool(0, "mixed", "b"), Pool(0, "mixed", "c")
    kw = dict(
        volume=(1.0,),
        layered=(False,),
        species=("a",),
        discharge=(),
        source=(-0.91,),
        amount={a: 0.0},
    )
    with pytest.raises(ValueError, match="outgoing liquid"):
        carry(one, 1.0, **kw)
    for change in (
        dict(amount={a: -1.0}),
        dict(amount={a: True}),
        dict(amount={Pool(False, "mixed", "a"): 0.0}),
        dict(source=(1.0,)),
        dict(source=(1.0,), inlet={(False, "a"): 1.0}),
        dict(amount={}),
        dict(radial=(1.0,)),
        dict(volume=(0.0,)),
        dict(cap=1.01),
        dict(source=(float("nan"),)),
        dict(species="a"),
        dict(species=b"a"),
        dict(stationary={Pool(0, 1, "a"): 1.0}),
        dict(stationary={Pool(0, "wall", 1): 1.0}),
        dict(stationary={"bad": 1.0}),
    ):
        with pytest.raises(ValueError):
            carry(one, 0.1, **(kw | change))
    for bad_amount, bad_transfers in (
        ({"bad": 1.0}, ()),
        ({Pool(False, "mixed", "a"): 1.0}, ()),
        ({a: 1.0, b: 0.0}, (Transfer(a, b, True),)),
        ({a: 1e308, b: 1e308, c: 0.0}, (Transfer(a, c, 1e308), Transfer(b, c, 1e308))),
        ({a: 1e308, b: 0.0, c: 0.0}, (Transfer(a, b, 1e308), Transfer(a, c, 1e308))),
    ):
        with pytest.raises(ValueError):
            redistribute(bad_amount, bad_transfers, 1.0)


def test_returning_layer_pulse():
    # Half-domain support remains clear of the periodic seam until the final knot.
    # Each layer translates by its signed speed times 1/8 and then returns.
    errors = []
    for n in (32, 64, 128):
        net = Network(n, tuple(Edge(i, (i + 1) % n, 1.0) for i in range(n)))
        start = {
            Pool(i, k, "x"): float(n // 4 <= i < n // 2) / (2 * n)
            for i in range(n)
            for k in ("core", "rim")
        }
        m = start
        dose = {"core": 0.0, "rim": 0.0}
        for sign in (1, -1):
            for _ in range(n // 4):
                step = carry(
                    net,
                    0.5 / n,
                    volume=(1 / n,) * n,
                    layered=(True,) * n,
                    species=("x",),
                    discharge=(sign,) * n,
                    source=(0.0,) * n,
                    amount=m,
                )
                m = step.amount
                assert fsum(m.values()) == approx(0.25)
                assert min(m.values()) >= 0
                if sign == 1:
                    for layer in dose:
                        dose[layer] += step.faces[n // 2 - 1, layer, "x"]
        for layer, p in (("core", 0.75), ("rim", 0.25)):
            assert dose[layer] == approx(p / 8)

            def moment(power, layer=layer, m=m, n=n):
                return 8 * fsum(
                    x * ((k.node + 0.5) / n - 0.375) ** power
                    for k, x in m.items()
                    if k.location == layer
                )

            assert moment(1) == approx(0.0)
            # Discrete top hat plus the variance of 2*(n/4) independent donor trials.
            assert moment(2) == approx((0.25**2 - 1 / n**2) / 12 + p * (1 - p) / (2 * n))
        errors.append(fsum(abs(m[k] - start[k]) for k in start))
    assert errors[0] > errors[1] > errors[2]


def test_two_branch_collection_and_local_replacement():
    net = Network(4, (Edge(0, 1, 1), Edge(0, 2, 3), Edge(1, 3, 1), Edge(2, 3, 3)))
    f = net.steady(pressure={0: 2.0, 3: 0.0})
    m = {Pool(i, "mixed", "a"): 10.0 * x for i, x in enumerate((4, 2, 3, 1))}
    kw = dict(
        discharge=f.discharge,
        source=f.source,
        volume=(10.0,) * 4,
        layered=(False,) * 4,
        species=("a",),
        amount=m,
        inlet={(0, "a"): 4.0},
    )
    trial = carry(net, 0.5, **kw)
    assert trial.amount[Pool(3, "mixed", "a")] == approx(10 + 1 + 4.5 - 2)
    assert [trial.faces[j, "core", "a"] + trial.faces[j, "rim", "a"] for j in (2, 3)] == approx(
        (1, 4.5)
    )
    local = carry(net, 0.5, **kw, replace_local=True)
    assert local.amount == approx(m)
    assert fsum(local.supplied.values()) == approx(8 + 1 + 4.5 + 2)
    assert fsum(local.removed.values()) == approx(fsum(local.supplied.values()))


def test_bad_head_resolution_and_atomic_rejection():
    net = Network(2, (Edge(0, 1, 1.0),))
    with pytest.raises(ValueError, match="pressure difference"):
        net.steady(injection=(1.0, 0.0), pressure={1: 1e20})
    g = 2.0**44
    for i, j, k in permutations(range(3)):
        pinned = Network(3, (Edge(i, j, 2.0**-10), Edge(j, k, g)))
        f = pinned.steady(pressure={i: 1024, j: 1 / g, k: 0})
        assert f.pressure[j] == 1 / g and f.discharge[1] == 1
    # Both pins can agree while cancellation erases the original wall load.
    stiff = Network(2, (Edge(0, 1, 2 * g),))
    with pytest.raises(ValueError, match="unresolved"):
        stiff.step(1.0, {1: Wall(8, 8, g, active=1 / g, exterior=1024)}, pressure={0: 1024})
    with pytest.raises(ValueError, match="volume"):
        Network(2, (Edge(0, 1, 6),)).step(1, {1: Wall(2.0**-54, 1, 1, active=1)}, pressure={0: 0})
    a, b = Pool(0, "core", "x"), Pool(0, "rim", "x")
    m = {a: 1.0, b: 3.0}
    # The total endpoint is positive but the half-volume is not representable.
    tiny = 2.0**-1074
    for volume, source, stock, reason in (
        (4 * tiny, -3 * tiny, 0.0, "layer volume"),
        (8.0, 0.0, tiny, "concentration"),
    ):
        with pytest.raises(ValueError, match=reason):
            carry(
                Network(1, ()),
                1.0,
                volume=(volume,),
                layered=(True,),
                species=("x",),
                amount={a: stock, b: 0.0},
                discharge=(),
                source=(source,),
                cap=1.0,
            )

    def bad_hook(amount, concentration):
        amount[a] = 0.0
        return ()

    with pytest.raises(TypeError):
        carry(
            Network(1, ()),
            0.1,
            volume=(1.0,),
            layered=(True,),
            species=("x",),
            amount=m,
            discharge=(),
            source=(0.0,),
            reaction=bad_hook,
        )
    # The exact binary64 cap is below 2.7/3. A rounded ratio hides the excess.
    x, y = Pool(0, "mixed", "x"), Pool(1, "mixed", "x")
    z = Pool(0, "wall", "x")
    for kind in ("reaction", "axial"):
        with pytest.raises(
            ValueError, match="gross debit" if kind == "reaction" else "outgoing liquid"
        ):
            carry(
                net,
                1.0,
                volume=(3.0, 3.0),
                layered=(False, False),
                species=("x",),
                amount={x: 3.0, y: 0.0, z: 0.0},
                stationary={z: 1.0},
                discharge=(0.0,),
                source=(0.0, 0.0),
                axial=(2.7 if kind == "axial" else 0.0,),
                reaction=(lambda *_: (Transfer(x, z, 2.7),)) if kind == "reaction" else None,
            )
    for stock in (1.0, 2.0**-1020):
        tick = stock / 2**54
        old = {a: stock, b: tick}
        parts = (Transfer(a, b, stock / 2), Transfer(a, b, stock / 2 - tick), Transfer(b, a, tick))
        for moves in permutations(parts):
            assert redistribute(old, moves, 1.0)[a] == 2 * tick
            with pytest.raises(ValueError, match="gross debit"):
                redistribute(old, (*moves, Transfer(a, b, 2 * tick)), 1.0)
        assert old == {a: stock, b: tick}
    assert m == {a: 1.0, b: 3.0}
    with pytest.raises(ValueError):
        redistribute(m, [Transfer(a, b, float("nan"))], 0.5)
    # Numerically singular pivot fails cleanly without RuntimeWarning.
    with pytest.raises(ValueError, match="invalid pressure factor"):
        Network(2, (Edge(0, 1, 1e20),)).step(1.0, {0: Wall(10.0, 10.0, 5e-11)})
    # An integer sign change must agree with the same floating-point flow.
    link = Network(2, (Edge(0, 1, 1),))
    left, right = Pool(0, "mixed", "x"), Pool(1, "mixed", "x")
    for face, drain, expected in (
        (np.uint8(1), 0, (1023, 1025)),
        (np.int8(-128), 0, (1152, 896)),
        (0, np.int8(-128), (896, 1024)),
    ):
        result = carry(
            link,
            1.0,
            volume=(1024, 1024),
            layered=(False, False),
            species=("x",),
            amount={left: np.uint16(1024), right: np.uint16(1024)},
            discharge=(face,),
            source=(drain, 0),
        )
        assert result.volume == expected
        assert (result.amount[left], result.amount[right]) == expected
        assert result.removed[left] == -float(drain)
    # Fractions containing NumPy integers and float32 inputs both work.
    v = Fraction(np.int64(1), np.int64(3))
    step = Network(1, ()).step(1.0, {0: Wall(v, 1.0, 1.0, active=0.1)})
    assert step.volume[0] == 1 / 3 and step.flow.rate == (0.0,)
    f32 = np.float32
    step32 = Network(2, (Edge(0, 1, f32(2.0)),)).step(
        f32(0.5),
        {1: Wall(f32(10.0), f32(10.0), f32(2.0), drag=f32(0.0), active=f32(0.5))},
        pressure={0: f32(1.0)},
    )
    assert abs(step32.residual) < 1e-12
    assert redistribute({a: f32(1.0), b: f32(0.0)}, [Transfer(a, b, f32(1.0))], f32(1.0))[
        b
    ] == approx(1.0)
    with pytest.raises(ValueError, match="gross debit"):
        redistribute(
            {a: f32(1.0), b: f32(0.0)},
            [Transfer(a, b, nextafter(float(f32(1.0)), inf))],
            f32(1.0),
        )
