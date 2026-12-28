"""Ideal mass action in the local operator. Check heat, active factors and tangents separately.

Run with CPU JAX x64. The JSON contains all requested checks even on a numerical miss.
A successful process means the current engine passed, including the negative controls.
"""

import argparse
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from cells.definitions import pump_composite_spec as cs
from cells.execution.runner import run
from cells.laws.reactions import mass_action
from cells.operators import species_reactions as sr
from tests import partition_fixtures as partition
from tests.unit.test_species_reactions_halfstep import CELL, bind
from validation.tissue import species_reactions_fixtures as fx


def initial_control(spec, model):
    return model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [0.0])))


def pair(k, multiplier, delta):
    raw = fx.species_world(("A", "B"), faces=False, dt=0.1, end=0.1)
    cell = raw["model"]["cells"][0]
    cell["volume_pL"] = 1.0
    cell["initial_amount_fmol"].update(A=1.0, B=1.0)
    species = [
        fx.species(s, moieties={"u": 1}, mu=m) for s, m in zip("AB", (0.0, delta), strict=True)
    ]
    route = fx.passive("p", CELL, {"A": 1}, {"B": 1}, k)
    spec, model, op, state, p = bind(
        fx.with_reactions(raw, species, [route], [("p", None, [(0.0, multiplier)])])
    )
    return spec, op, state, p, initial_control(spec, model)


def scale():
    def read(st, p, u, xp):
        net = sr.network(p, u.reaction_multiplier, xp=xp)
        rates = sr.route_rates(sr.node_amounts(st, p, xp=xp), net, p, xp=xp)
        return net.on[0], rates.rate[0]

    compiled = jax.jit(lambda *args: read(*args, jnp))
    rows = []
    for k, m, decades in ((1e-200, 1e-200, 400), (1e-100, 1e-100, 200), (1.0, 0.0, 400)):
        delta = decades * math.log(10)
        _, _, state, p, control = pair(k, m, delta)
        with localcontext() as ctx:
            ctx.prec = 60
            expected = float(Decimal(k) * Decimal(m) * (1 - Decimal(delta).exp()))
        for name, fn in (("numpy", lambda *a: read(*a, np)), ("jax", compiled)):
            on, rate = fn(state, p, control)
            active = k > 0 and m > 0
            ok = bool(on) == active and math.isclose(float(rate), expected, rel_tol=2e-12)
            rows.append(
                dict(
                    backend=name,
                    k=k,
                    multiplier=m,
                    enabled=bool(on),
                    expected_fmol_s=expected,
                    actual_fmol_s=float(rate),
                    passed=ok,
                )
            )
    return dict(rows=rows, passed=all(r["passed"] for r in rows))


def tangent():
    spec, op, state, layout, u = pair(1.0, 1.0, 0.0)
    index = list(spec.model.species_ids).index("A")
    st, p, control = jax.tree.map(jnp.asarray, (state, layout, u))
    h = 0.05

    def extent(x):
        changed = st._replace(amount_increment=st.amount_increment.at[index, 0].add(x - 1.0))
        after, valid = op.half_step(changed, h, control, p, xp=jnp)
        return after.reaction_extent_fmol[0], valid

    evaluate = jax.jit(jax.value_and_grad(extent, has_aux=True))
    slope = h * (1 - h + 2 * h**2 / 3)
    rows = []
    for x in (0.99, 1.0, 1.01):
        (y, valid), derivative = evaluate(x)
        step = 1e-5
        right, ok_r = extent(x + step)
        left, ok_l = extent(x - step)
        centered = float(right - left) / (2 * step)
        ok = (
            bool(valid & ok_r & ok_l)
            and abs(float(y) - (x - 1) * slope) < 1e-14
            and abs(centered - slope) < 1e-10
            and abs(float(derivative) - slope) < 1e-12
        )
        rows.append(
            dict(a_fmol=x, extent_fmol=float(y), ad=float(derivative), centered=centered, passed=ok)
        )
    return dict(slope=slope, rows=rows, passed=all(r["passed"] for r in rows))


def flux():
    """Unit-rate A ⇌ B at B=1. Compare both standalone helpers with the operator."""
    alpha = jnp.array([1.0, 0.0])
    beta = jnp.array([0.0, 1.0])

    def dense(x):
        a = jnp.stack((x, jnp.ones_like(x)))[:, None]
        return mass_action.reversible_flux(a, alpha[:, None], beta[:, None], 0.0, 1.0)[0][0]

    def entries(x):
        log_a = jnp.log(jnp.stack((x, jnp.ones_like(x))))
        return mass_action.reversible_flux_entries(log_a, alpha, beta, 0.0, 1.0)[0]

    def operator(x):
        return sr._passive_ideal_flux(jnp.log(x), 0.0, 1.0, 0.0, True, xp=jnp)[0]

    rows = []
    h = 1e-6
    for fn in (dense, entries, operator):
        evaluate = jax.jit(jax.value_and_grad(fn))
        for x in (0.99, 1.0, 1.01):
            value, slope = map(float, evaluate(x))
            centered = float((fn(x + h) - fn(x - h)) / (2 * h))
            rows.append(
                dict(
                    path=fn.__name__,
                    activity=x,
                    rate=value,
                    ad=slope,
                    centered=centered,
                    passed=abs(value - (x - 1)) < 1e-14
                    and abs(slope - 1) < 1e-13
                    and abs(centered - 1) < 1e-9,
                )
            )
    return dict(rows=rows, passed=all(row["passed"] for row in rows))


def columns():
    """A ⇌ B. Compare rate Jacobians in each API's native input coordinates."""
    # The four families share a batch so every equilibrium row has active
    # neighbors. Keep the bias independent of B when perturbing the inputs.
    centers = ((1, 1, 1.0), (2, 2, 0.75), (2, 1, 3.0), (1, 2, 0.5))
    h = 2**-17
    cases = [
        (a * (1 + i / 32), b, math.log(a / b), s, i) for a, b, s in centers for i in (-1, 0, 1)
    ]
    alpha, beta = jnp.eye(2, dtype=jnp.float64)

    def dense(x):
        a, b, bias, scale = x.T
        rate, affinity = mass_action.reversible_flux(
            jnp.stack((a, b), axis=-1)[..., None],
            alpha[:, None],
            beta[:, None],
            bias[:, None],
            scale[:, None],
        )
        return rate[:, 0], affinity[:, 0]

    def entries(x):
        return mass_action.reversible_flux_entries(x[:, :2], alpha, beta, x[:, 2], x[:, 3])

    def operator(x):
        u, v, bias, scale = x.T
        return sr._passive_ideal_flux(u, v + bias, scale, jnp.log(scale), True, xp=jnp)[:2]

    rows = []
    for read in (dense, entries, operator):
        log_input = read is not dense
        inputs = np.array([c[:4] for c in cases], dtype=np.float64)
        if log_input:
            inputs[:, :2] = np.log(inputs[:, :2])

        def rate(x, fn=read):
            return fn(x)[0]

        evaluate = jax.jit(read)
        value, affinity = map(np.asarray, evaluate(inputs))
        forward, reverse = (
            np.asarray(jax.jit(differentiate(rate))(inputs))
            for differentiate in (jax.jacfwd, jax.jacrev)
        )
        for j, (a, b, bias, s, offset) in enumerate(cases):
            ratio = math.exp(bias)
            diff = a - b * ratio
            expected = np.array([s, -s * ratio, -s * b * ratio, diff])
            if log_input:
                expected[:2] *= [a, b]
            # Perturb only this row, including at the exact zero of the
            # implemented affinity. Check the entire cross-row AD block too.
            fd = []
            for axis in range(4):
                du = np.zeros_like(inputs)
                du[j, axis] = h
                plus = float(evaluate(inputs + du)[0][j])
                minus = float(evaluate(inputs - du)[0][j])
                fd.append((plus - minus) / (2 * h))
            other = np.arange(len(cases)) != j
            separate = all(np.all(x[j, other] == 0) for x in (forward, reverse))
            exact_tie = bool(affinity[j] == 0)
            checks = dict(
                affinity=exact_tie == (offset == 0)
                and math.isclose(affinity[j], math.log(a / b) - bias, abs_tol=2e-15, rel_tol=0),
                value=math.isclose(value[j], s * diff, abs_tol=2e-14, rel_tol=0),
                forward=np.allclose(forward[j, j], expected, atol=1e-13, rtol=0),
                reverse=np.allclose(reverse[j, j], expected, atol=1e-13, rtol=0),
                centered=np.allclose(fd, expected, atol=1e-9, rtol=0),
                separate=separate,
            )
            rows.append(
                dict(
                    path=read.__name__,
                    coordinates="log activities" if log_input else "activities",
                    inputs=inputs[j].tolist(),
                    equilibrium=offset == 0,
                    affinity=float(affinity[j]),
                    rate_fmol_s=float(value[j]),
                    expected=expected.tolist(),
                    forward=forward[j, j].tolist(),
                    reverse=reverse[j, j].tolist(),
                    centered=fd,
                    checks={k: bool(v) for k, v in checks.items()},
                    passed=all(checks.values()),
                )
            )
    return dict(
        order=["A", "B", "reverse bias", "scale"],
        centered_step=h,
        rows=rows,
        passed=all(row["passed"] for row in rows),
    )


def heat_reference(case, volume, temperature, h):
    """Independent continuous four-species balance. Concentrations in mM, heat in pJ."""
    q = np.array(case["driven_matrix"]) / h
    # The matrix already contains column-balancing diagonal entries.
    assert np.max(np.abs(q.sum(axis=0))) < 1e-12
    start = np.array(case["amount_fmol"])
    gas = 6.02214076e23 * 1.380649e-23
    nu = np.array([-1, -1, 1, 1])
    ratio = math.exp(nu @ case["standard_mu_RT"])

    def flux(y):
        a, b, c, d = y[:4]
        f, r = a * b, ratio * c * d
        return 0.001 * (f - r) / h, math.log(f / r)

    def rhs(t, y):
        j, affinity = flux(y)
        heat = 1e-3 * gas * temperature * volume * j * affinity
        return np.r_[q @ y[:4] + j * nu, heat]

    rows = []
    for method, divisor in (("DOP853", 10), ("RK45", 250)):
        solution = solve_ivp(
            rhs,
            (0, h),
            np.r_[start, 0.0],
            method=method,
            atol=1e-16,
            rtol=1e-12,
            max_step=h / divisor,
            events=lambda t, y: flux(y)[0],
        )
        assert solution.success and np.all(solution.y[:4] > 0)
        assert np.max(abs(solution.y[:4].sum(axis=0) - start.sum())) < 2e-12
        rows.append(
            dict(
                method=method,
                heat_pJ=float(solution.y[-1, -1]),
                crossings_us=(1e6 * solution.t_events[0]).tolist(),
            )
        )
    assert abs(rows[0]["heat_pJ"] - rows[1]["heat_pJ"]) < 1e-13
    assert all(len(r["crossings_us"]) == 2 for r in rows)
    np.testing.assert_allclose(rows[0]["crossings_us"], rows[1]["crossings_us"], atol=1e-6, rtol=0)
    return rows


def mixed_world(case, h):
    """Reuse the FR-89 concentration vector and scaled clock on the ideal branch."""
    assert case["h_s"] == 1
    names = "ABCD"
    sites = {"cells": "all"}
    reactions = [fx.passive("p", sites, {"A": 1, "B": 1}, {"C": 1, "D": 1}, 0.001 / h)]
    for i, row in enumerate(case["driven_matrix"]):
        for j, k in enumerate(row):
            if i != j:
                reactions.append(
                    fx.mass_action(f"r{j}_{i}", sites, {names[j]: 1}, {names[i]: 1}, k / h)
                )
    raw = partition.with_reactions(
        partition.divided(),
        species_conc=list(zip(names, case["amount_fmol"], strict=True)),
        moieties={s: {"u": 1} for s in names},
        mu=dict(zip(names, case["standard_mu_RT"], strict=True)),
        reactions=reactions,
    )
    raw["experiment"]["observation_times"] = [0.0, 0.001, 0.002, 0.003, 0.004]
    return raw


def heat():
    case = json.loads((Path(__file__).parent / "data/saturable_reaction.json").read_text())[
        "mixed_node"
    ]
    h = partition.DT / 2
    raw = mixed_world(case, h)
    spec, model, _, state, layout = bind(raw)
    op = next(o for o in model.splits if o.LAW_ID == sr.LAW_ID)
    control = initial_control(spec, model)
    reference = heat_reference(
        case, raw["model"]["cells"][0]["volume_pL"], raw["model"]["temperature_K"], h
    )
    target = reference[0]["heat_pJ"]

    def probe(st, u, p, xp):
        view = model.reader_view(op, p, st, xp=xp)
        terms = sr.half_step_terms(st, u.reaction_multiplier, h, p, xp=xp, active=view.active)
        diss = [r[0] * a[0] for r, a in zip(terms.rates, terms.affinities, strict=True)]
        quad = h * sr.R * p.temperature * 1e-3 * (diss[0] + diss[1] + 4 * diss[2]) / 6
        end, ok = op.half_step(st, h, u, p, xp=xp, view=view)
        # Inspect the samples independently of the implementation's branch predicate.
        positive = (terms.end_affinity[0] > 0) & xp.all(xp.stack([r[0] > 0 for r in terms.rates]))
        return (
            ok & terms.valid & terms.mixed[0],
            positive,
            quad,
            terms.free_energy[0] + terms.heat[0] - terms.work[0],
            end.reaction_dissipated_energy_pJ[0],
            terms.route_heat[0],
        )

    rows = []
    for backend, fn in (
        ("numpy", lambda *a: probe(*a, np)),
        ("jax", jax.jit(lambda *a: probe(*a, jnp))),
    ):
        valid, same, quad, balance, booked, route = (v.item() for v in fn(state, control, layout))
        ok = (
            valid
            and same
            and abs(balance) < 1e-12
            and quad > 0
            and booked >= 0
            and route >= 0
            and abs(booked - route) < 1e-14
            and abs(booked - quad) < 1e-14
        )
        rows.append(
            dict(
                backend=backend,
                accepted=valid,
                sampled_signs_agree=same,
                residual_pJ=balance,
                stage_pJ=quad,
                booked_pJ=booked,
                route_pJ=route,
                stage_fraction=quad / target,
                passed=ok,
            )
        )

    # Fix the controls and active cells throughout this first chemical half-step.
    refined = []
    for count in (1, 2, 8, 64, 256):
        current = state
        for _ in range(count):
            view = model.reader_view(op, layout, current, xp=np)
            current, ok = op.half_step(current, h / count, control, layout, xp=np, view=view)
            assert ok
        value = float(current.reaction_dissipated_energy_pJ[0])
        refined.append(dict(substeps=count, heat_pJ=value, relative_error=value / target - 1))
    result = run(spec)
    first_step = float(result.history.reaction_dissipated_energy_pJ[1, 0])
    residual = float(result.diagnostics["max_energy_balance_relative"])
    return dict(
        half_step_s=h,
        reference=reference,
        rows=rows,
        refinement=refined,
        first_step_pJ=first_step,
        max_run_residual=residual,
        passed=(
            all(r["passed"] for r in rows)
            and abs(refined[-1]["relative_error"]) < 5e-5
            and residual < 1e-10
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sections = {fn.__name__: fn for fn in (scale, tangent, heat, flux, columns)}
    parser.add_argument("section", nargs="?", choices=sections)
    selected = parser.parse_args().section
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    report = {name: fn() for name, fn in sections.items() if selected in (None, name)}
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(int(not all(row["passed"] for row in report.values())))
