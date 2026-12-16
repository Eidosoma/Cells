"""FR-90. Compare the same reaction step before and after symmetric partition."""

import argparse
import json
import math

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import parse_spec
from cells.operators import partition
from cells.operators import species_reactions as sr
from cells.registry.models import get_model
from tests import partition_fixtures as fx
from validation.tissue import species_reactions_fixtures as rfx


def routes():
    # Nonlinear passive A + B ⇌ C, driven 2A → C. The nonunit standard
    # concentration makes the change in molecularity observable.
    return [
        rfx.passive("join", {"cells": "all"}, {"A": 1, "B": 1}, {"C": 1}, 3.0),
        rfx.mass_action("drain", {"cells": "all"}, {"A": 2}, {"C": 1}, 0.6),
    ]


def trial(xp):
    raw = fx.with_reactions(fx.divided(), reactions=routes(), c0=0.7)
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    batch = cs.control_values(spec, [fx.EVENT])
    control = model.CONTROL_TYPE(*(v[0] for v in batch))
    rxn = next(o for o in model.splits if o.LAW_ID == sr.LAW_ID)
    split = next(o for o in model.events if o.LAW_ID == partition.LAW_ID)
    rows, volume = np.asarray(p.reaction_rows), np.asarray(p.volume)
    anchor = np.asarray(p.amount_reference)[rows]
    np.testing.assert_array_equal(p.reaction_route_node, [0, 1, 2] * 2)
    np.testing.assert_array_equal(
        p.reaction_route_law, [sr.PASSIVE] * 3 + [sr.DRIVEN_MASS_ACTION] * 3
    )

    def divide(s, u, par):
        return split.event(s, u, par, xp=xp, view=lambda z: model.view(par, z, xp=xp))

    def advance(s, u, par):
        view = model.reader_view(rxn, par, s, xp=xp)
        net = sr.network(par, u.reaction_multiplier, xp=xp, active=view.active)
        n = sr.node_amounts(s, par, xp=xp, active=view.active)
        rates, gross = sr.route_rates(n, net, par, xp=xp, one_way=True)
        out, ok = rxn.half_step(s, 0.5 * fx.DT, u, par, xp=xp, view=view)
        return out, ok, rates.rate, rates.affinity, *gross

    if xp is jnp:
        advance, divide = jax.jit(advance), jax.jit(divide)
        state, control, p = jax.tree.map(jnp.asarray, (state, control, p))

    def amounts(s):
        return anchor + np.asarray(s.amount_increment)[rows]

    def step(s, u):
        out, ok, *values = advance(s, u, p)
        assert bool(ok)
        return out, np.asarray(values).reshape(4, 2, 3)

    # A nonzero prehistory separates the live amounts from the birth anchors.
    parent = state
    for _ in range(round(2 * fx.EVENT / fx.DT)):
        parent, _ = step(parent, control)
    born, ok = divide(parent, control, p)
    assert bool(ok)
    continued, before = step(parent, control)
    daughters, after = step(born, control)
    # Inactive routes have zero flux. Raw affinities include padding until
    # observe applies the live and passive masks.
    assert not before[[0, 2, 3], :, 1:].any() and not after[[0, 2, 3], :, 0].any()
    if xp is np:
        for st, idle in ((parent, [1, 2]), (born, [0])):
            obs = rxn.observe(0, st, control, p, model.view(p, st, xp=np), model, spec)
            assert not obs["reaction_affinity_RT"].reshape(2, 3)[:, idle].any()
    n = amounts(parent)[:, 0]
    np.testing.assert_allclose(
        amounts(born)[:, 1:], np.stack([n, n], axis=1) / 2, rtol=2e-13, atol=0
    )
    a, b, c = n / volume[0]
    forward = 3 * volume[0] * a * b / 0.7
    reverse = 3 * volume[0] * c * math.exp(-0.2)
    expected = [forward - reverse, 0.6 * volume[0] * a**2]
    np.testing.assert_allclose(before[0, :, 0], expected, rtol=2e-13, atol=0)
    np.testing.assert_allclose(before[1, 0, 0], math.log(forward / reverse), rtol=2e-13, atol=0)
    for child in (1, 2):
        np.testing.assert_allclose(
            after[[0, 2, 3], :, child], before[[0, 2, 3], :, 0] / 2, rtol=2e-13, atol=0
        )
        np.testing.assert_allclose(after[1, 0, child], before[1, 0, 0], rtol=2e-13, atol=0)
    delta = amounts(daughters)[:, 1:].sum(axis=1) - amounts(continued)[:, 0]
    assert np.max(abs(delta)) < 1e-14

    def ext(s):
        return np.asarray(s.reaction_extent_fmol).reshape(2, 3)

    assert not ext(parent)[:, 1:].any()
    np.testing.assert_array_equal(ext(daughters)[:, 0], ext(parent)[:, 0])
    extent_error = ext(daughters).sum(axis=1) - ext(continued)[:, 0]
    assert np.max(abs(extent_error)) < 1e-14
    for name in sr.CELL_FIELDS:
        np.testing.assert_array_equal(
            np.asarray(getattr(parent, name))[..., 0], np.asarray(getattr(daughters, name))[..., 0]
        )
    # Only d2's passive multiplier changes. The sum of the two passive
    # rates must now be 1.5 times the parent rate, with identical affinity.
    gain = np.asarray(control.reaction_multiplier).copy()
    gain[2] *= 2
    _, changed = step(born, control._replace(reaction_multiplier=xp.asarray(gain)))
    gain_ratio = changed[0, 0].sum() / before[0, 0, 0]
    assert math.isclose(gain_ratio, 1.5, rel_tol=2e-13)
    np.testing.assert_array_equal(changed[1, 0], after[1, 0])
    return dict(
        parent_rate_fmol_s=before[0, :, 0].tolist(),
        summed_rate_fmol_s=after[0].sum(axis=1).tolist(),
        parent_affinity_RT=float(before[1, 0, 0]),
        max_stock_delta_fmol=float(np.max(abs(delta))),
        max_extent_delta_fmol=float(np.max(abs(extent_error))),
        changed_rate_ratio=float(gain_ratio),
    )


def lineage(xp, *, stagger, before, reverse):
    """Two splits per path. Advance an undivided twin from the same initial state."""
    raw = fx.divided(second=0.004, end=0.008)
    if stagger:
        raw["experiment"]["partition_events"][2]["time"] = 0.006
    # Vary signed passive flux independently of timing and declaration order.
    c = 0.8 if reverse else 0.1
    raw = fx.with_reactions(
        raw,
        reactions=routes(),
        c0=0.7,
        before_partition=before,
        species_conc=(("A", 1.0), ("B", 0.25), ("C", c)),
    )
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    rxn = next(o for o in model.splits if o.LAW_ID == sr.LAW_ID)
    split = next(o for o in model.events if o.LAW_ID == partition.LAW_ID)
    times = np.arange(8) * fx.DT
    batch = cs.control_values(spec, times)
    np.testing.assert_array_equal(p.reaction_route_node, list(range(7)) * 2)
    rows = np.asarray(p.reaction_rows)
    assert [spec.model.species_ids[r] for r in rows] == ["A", "B", "C"]
    anchor = np.asarray(p.amount_reference)[rows]
    v = np.asarray(p.volume)
    np.testing.assert_array_equal(v / v[0], [1, 0.5, 0.5, 0.25, 0.25, 0.25, 0.25])

    def event(s, u, p):
        return split.event(s, u, p, xp=xp, view=lambda z: model.view(p, z, xp=xp))

    def tick(s, u, p):
        return rxn.half_step(s, fx.DT / 2, u, p, xp=xp, view=model.reader_view(rxn, p, s, xp=xp))

    if xp is jnp:
        event, tick = jax.jit(event), jax.jit(tick)
        state, p = jax.tree.map(jnp.asarray, (state, p))

    def stock(s):
        return anchor + np.asarray(s.amount_increment)[rows]

    def ext(s):
        return np.asarray(s.reaction_extent_fmol).reshape(2, 7)

    def same_history(old, new, mask):
        np.testing.assert_array_equal(ext(old)[:, mask], ext(new)[:, mask])
        for name in sr.CELL_FIELDS:
            x, y = (np.asarray(getattr(z, name))[..., mask] for z in (old, new))
            assert x.tobytes() == y.tobytes(), name

    # Reconstruct each route independently from A,B,C stocks. The columns
    # are (-1,-1,1) and (-2,0,1). B fixes the first, C fixes their sum.
    start = stock(state)[:, 0]
    twin = state
    worst = dict(stock=0.0, extent=0.0, reconstructed=0.0, per_cell=0.0)

    def check(label, delta):
        worst[label] = max(worst[label], float(np.max(np.abs(delta))))
        assert worst[label] < 1e-14, (label, delta)

    series = []
    for j in range(len(times)):
        u = model.CONTROL_TYPE(*(xp.asarray(z[j]) for z in batch))
        previous = state
        state, ok = event(state, u, p)
        assert bool(ok)
        same_history(previous, state, np.ones(7, dtype=bool))
        phase = np.asarray(partition.phases(state, p, xp=np))
        live = phase == 1
        ids = (
            [0] if j < 2 else [1, 2] if j < 4 else [2, 3, 4] if stagger and j < 6 else [3, 4, 5, 6]
        )
        np.testing.assert_array_equal(np.flatnonzero(live), ids)
        assert not ext(state)[:, phase == 0].any()
        # At birth and after both chemistry half-steps, all concentrations
        # agree with the twin even while live cells have different volumes.
        for sub in range(3):
            if sub:
                old = state
                state, ok = tick(state, u, p)
                twin, twin_ok = tick(twin, u, p)
                assert bool(ok) and bool(twin_ok)
                same_history(old, state, ~live)
            n = stock(state)[:, live]
            ref = stock(twin)[:, 0]
            check("stock", n.sum(axis=1) - ref)
            check("per_cell", n - ref[:, None] * (v[live] / v[0]))
            ledger = ext(state).sum(axis=1)
            check("extent", ledger - ext(twin)[:, 0])
            join = start[1] - n[1].sum()
            drain = n[2].sum() - start[2] - join
            check("reconstructed", ledger - [join, drain])
            check("reconstructed", n[0].sum() - start[0] + join + 2 * drain)
        series.append(int(live.sum()))

    retired = ext(state)[:, phase == 2].sum(axis=1)
    lost = ext(state)[:, live].sum(axis=1) - ext(twin)[:, 0]
    check("extent", lost + retired)
    # Omitting the ancestors must be observable even on the reverse route.
    assert np.all(np.abs(lost) > 1e-5)
    assert (ledger[0] < 0) == reverse and ledger[1] > 0
    return dict(
        live_by_step=series,
        checked_states=3 * len(series),
        max_error_fmol=worst,
        total_extent_fmol=ledger.tolist(),
        retired_extent_fmol=retired.tolist(),
        live_only_error_fmol=lost.tolist(),
    )


def replay(xp):
    results = {}
    for reverse in (False, True):
        pair = {}
        for stagger in (False, True):
            name = "staggered" if stagger else "simultaneous"
            a, b = (lineage(xp, stagger=stagger, before=x, reverse=reverse) for x in (False, True))
            assert a == b
            pair[name] = dict(a, matching_declaration_orders=2)
        np.testing.assert_allclose(
            pair["simultaneous"]["total_extent_fmol"],
            pair["staggered"]["total_extent_fmol"],
            atol=1e-14,
            rtol=0,
        )
        results["reverse" if reverse else "forward"] = pair
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lineage", action="store_true", help="two generations and retired histories"
    )
    probe = replay if parser.parse_args().lineage else trial
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        print(
            json.dumps(
                {k: probe(xp) for k, xp in (("numpy", np), ("jax_cpu", jnp))},
                indent=2,
                allow_nan=False,
            )
        )
