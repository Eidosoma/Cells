"""FR-89 exact-law, equilibrium mode and mixed-node controls on the native route layout."""

import itertools
import json
from decimal import Decimal, localcontext
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from cells.operators import species_reactions as sr
from tests.unit.test_species_reactions_halfstep import CELL, bind, step
from validation.tissue import species_reactions_fixtures as fx

DATA = Path(__file__).parent / "data/saturable_reaction.json"


def route(name, reactants, products, rate=1.0, m=1, denom="common_modular", km=None, factors=()):
    return dict(
        id=name,
        law=sr.PASSIVE_SATURABLE_LAW,
        sites=CELL,
        reactants=reactants,
        products=products,
        catalyst=None,
        max_rate_mM_per_s=rate,
        saturation_mM=km or {},
        denominator=denom,
        affinity_share=m,
        factors=list(factors),
    )


def host(names, amounts, reactions, potentials=None):
    raw = fx.species_world(names, faces=False, dt=0.01, end=0.02)
    cell = raw["model"]["cells"][0]
    cell["volume_pL"] = 1.0
    cell["initial_amount_fmol"].update(zip(names, amounts, strict=True))
    listed = [
        fx.species(s, moieties={"unit": 1}, mu=float(mu))
        for s, mu in zip(names, potentials or [0.0] * len(names), strict=True)
    ]
    data = fx.with_reactions(
        raw, listed, reactions, [(r["id"], None, [(0.0, 1.0)]) for r in reactions]
    )
    spec, model, op, state, layout = bind(data)
    assert isinstance(op, sr.ExtendedLocalSpeciesReactions)
    return spec, model, op, state, layout


def native_rates(layout):
    def rates(amounts, multiplier, xp):
        net = sr._extended_network(layout, multiplier, xp=xp)
        rates, (forward, reverse) = sr._extended_route_rates(amounts, net, layout, xp=xp)
        return rates.rate, forward, reverse, rates.affinity

    return (lambda n, m: rates(n, m, np)), jax.jit(lambda n, m: rates(n, m, jnp))


def ordinary(data):
    choices = list(
        itertools.product(
            data["denominators"],
            data["affinity_shares"],
            data["basal_fractions"],
            data["factor_kinds"],
        )
    )
    reactions = []
    for i, (denom, m, basal, kind) in enumerate(choices):
        factor = dict(
            law=kind,
            species="E",
            half_saturation_mM=1.0,
            hill_coefficient=2.0,
            basal_fraction=basal,
        )
        reactions.append(
            route(
                f"route_{i:03d}",
                {"A": 1},
                {"B": 1},
                m=m,
                denom=denom,
                km={"A": 0.5, "B": 2.0},
                factors=[factor],
            )
        )
    _, _, op, state, p = host(("A", "B", "E"), [1, 1, 1], reactions)
    n = sr.node_amounts(state, p, xp=np)
    enabled = np.ones(len(choices))
    evaluate = native_rates(p)
    count, max_error = 0, 0.0
    for q, enzyme in itertools.product(data["product_to_reactant"], data["regulator_mM"]):
        n[:3, 0] = [1, q, enzyme]
        expected = []
        for denom, m, basal, kind in choices:
            d = Decimal
            a, b, e = d(2), d(q) / 2, d(enzyme) ** 2
            m = d(m)
            pr, pp = (1 + a) ** (1 / m), (1 + b) ** (1 / m)
            den = pr + pp - 1 if denom == "common_modular" else pr * pp
            factor = (e if kind == "hill_activation" else 1) / (1 + e)
            scale = a ** (1 / m) / den * (d(basal) + (1 - d(basal)) * factor)
            root = d(q) ** (1 / m)
            fwd = scale / sum(root**j for j in range(int(m)))
            expected.append([scale * (1 - root), fwd, fwd * d(q), -d(q).ln()])
        want = np.asarray(expected, dtype=float).T
        for engine in evaluate:
            actual = np.asarray(engine(n, enabled))
            np.testing.assert_allclose(actual, want, rtol=3e-13, atol=1e-16)
            np.testing.assert_array_equal(np.sign(actual[0]), np.sign(want[3]))
            assert np.all(actual[0] * actual[3] >= 0)
            np.testing.assert_allclose(actual[1] / actual[2], 1 / q, rtol=2e-14)
            max_error = max(max_error, float(np.max(np.abs(actual - want))))
            count += len(choices)
    for engine in evaluate:
        off = np.asarray(engine(n, np.zeros_like(enabled)))
        assert np.all(off[:3] == 0) and np.all(off[3] != 0)
    _, ok = step(op, state, p, enabled, 1e-4)
    assert ok
    return dict(
        active_route_observations=count,
        disabled_observations=2 * len(choices),
        max_abs_error=max_error,
    )


def spectra():
    """Compare the sparse native bound to a dense equilibrium Jacobian and its real spectrum."""
    reactions = [
        route("ab", {"A": 1}, {"B": 1}, rate=2.0, m=3),
        route("bc", {"B": 1}, {"C": 1}, rate=0.25, m=2),
        route("aabb", {"A": 2}, {"B": 2}, rate=0.5, m=4),
        route("cd", {"C": 1}, {"D": 1}, rate=0.625),
        route("abcc", {"A": 1, "B": 1}, {"C": 2}, rate=0.5, m=2),
    ]
    _, _, _, state, p = host(("A", "B", "C", "D"), [1, 1, 1, 1], reactions)
    n = sr.node_amounts(state, p, xp=np)
    net = sr._extended_network(p, np.ones(len(reactions)), xp=np)

    def dynamics(x):
        nn = jnp.asarray(n).at[:, 0].set(x)
        net_j = sr._extended_network(p, jnp.ones(len(reactions)), xp=jnp)
        rates, _ = sr._extended_route_rates(nn, net_j, p, xp=jnp)
        return sr._change(rates.rate, net_j, xp=jnp)[:, 0]

    jac = np.asarray(jax.jit(jax.jacfwd(dynamics))(n[:, 0]))
    # This host has one unit volume and equal unit equilibrium stocks.
    nu = np.array([[-1, 1, 0, 0], [0, -1, 1, 0], [-2, 2, 0, 0], [0, 0, -1, 1], [-1, -1, 2, 0.0]])
    j0 = np.array([2 / 3, 0.25 / 2, 0.5 / 4, 0.625, 0.5 / 2])
    exact = (nu.T * j0) @ nu
    np.testing.assert_allclose(-jac, exact, atol=2e-15)
    eigen = np.linalg.eigvalsh(exact)
    stocks = jnp.asarray(n)

    @jax.jit
    def compiled_bound(active, f, r):
        return sr._spectral_bound(net._replace(on=active), f, r, stocks, xp=jnp)

    # Exercise both sides of min(trace, row maximum) by switching off routes.
    rows = []
    for mask in ([1, 1, 1, 1, 1], [1, 1, 1, 1, 0], [0, 0, 0, 0, 1], [0, 0, 0, 0, 0]):
        m = np.array(mask, dtype=float)
        net_m = net._replace(on=m.astype(bool))
        _, (f, r) = sr._extended_route_rates(n, net_m, p, xp=np)
        g = j0 * m
        dense = (nu.T * g) @ nu
        trace = float(np.trace(dense))
        row = float(np.max((np.abs(nu).T * g) @ np.abs(nu).sum(axis=1)))
        rho = float(np.linalg.eigvalsh(dense)[-1])
        for result in (sr._spectral_bound(net_m, f, r, n, xp=np), compiled_bound(net_m.on, f, r)):
            bound = float(result[0])
            np.testing.assert_allclose(bound, min(trace, row), atol=2e-15)
            assert rho <= bound + 2e-15
        rows.append(dict(routes=mask, rho=rho, trace=trace, row_bound=row, bound=bound))
    assert any(row["row_bound"] < row["trace"] for row in rows)
    assert any(row["trace"] < row["row_bound"] for row in rows)
    return dict(
        eigenvalues=eigen.tolist(),
        max_jacobian_error=float(np.max(np.abs(-jac - exact))),
        cases=rows,
    )


def mixed(case):
    names = ("A", "B", "C", "D")
    reactions = [route("ab_cd", {"A": 1, "B": 1}, {"C": 1, "D": 1}, rate=0.001)]
    for i, rates in enumerate(case["driven_matrix"]):
        for j, rate in enumerate(rates):
            if i != j:
                reactions.append(
                    fx.mass_action(f"d{j}to{i}", CELL, {names[j]: 1}, {names[i]: 1}, rate)
                )
    _, _, op, state, p = host(names, case["amount_fmol"], reactions, case["standard_mu_RT"])
    m = np.ones(len(reactions))

    def run(xp):
        st = sr._extended_half_step_terms(state, m, case["h_s"], p, xp=xp)
        return (
            st.valid,
            st.nonreversing[0],
            st.raw_share[0],
            st.quadrature[0],
            st.route_heat[0],
            st.free_energy[0],
            st.work[0],
        )

    backend = {}
    for label, fun in (("numpy", lambda: run(np)), ("jax_cpu", jax.jit(lambda: run(jnp)))):
        ok, nr, share, q, heat, dg, work = map(np.asarray, fun())
        assert ok and nr and share < 0 < q and q == heat
        assert abs(work - dg - heat) < 2e-14
        backend[label] = dict(
            raw_share_pJ=float(share),
            stage_heat_pJ=float(heat),
            residual_pJ=float(work - dg - heat),
        )
    st, ok = step(op, state, p, m, case["h_s"])
    assert ok and op.domain_valid(st, p, None, xp=np)
    assert st.reaction_route_heat_pJ[0] == backend["numpy"]["stage_heat_pJ"]
    return backend


def extreme(case):
    """The dominant unscaled rate can overflow with finite complete-turn fluxes."""
    results = []
    rate = float(case["capacity_mM_s"])
    rxn = route("range", {"A": 1}, {"B": 1}, rate=rate, m=case["share"])
    _, _, _, state, p = host(("A", "B"), [4, 4], [rxn])
    n = sr.node_amounts(state, p, xp=np)
    for capacity in (rate / 2, rate):
        layout = p._replace(reaction_rate_constant=np.array([capacity]))
        engines = native_rates(layout)
        for b in case["product_mM"]:
            n[1, 0] = b
            a = Decimal.from_float(float(case["reactant_mM"]))
            b_ref = Decimal.from_float(float(b))
            # At m=2 and with no denominator factors the net is Vmax*(sqrt(A)-sqrt(B)).
            cap = Decimal.from_float(capacity)
            root = a.sqrt() + b_ref.sqrt()
            expected = np.array(
                [
                    float(cap * (a.sqrt() - b_ref.sqrt())),
                    float(cap * a / root),
                    float(cap * b_ref / root),
                ]
            )
            assert np.all(np.isfinite(expected))
            observations = []
            for engine in engines:
                with np.errstate(over="ignore", invalid="ignore"):
                    actual = np.asarray(engine(n, np.ones(1)))[:3, 0]
                np.testing.assert_allclose(actual[1:], expected[1:], rtol=3e-13)
                finite = bool(np.isfinite(actual[0]))
                if capacity == rate / 2:
                    assert finite
                if finite:
                    np.testing.assert_allclose(actual[0], expected[0], rtol=5e-12)
                kind = "finite"
                if np.isnan(actual[0]):
                    kind = "NaN"
                elif np.isinf(actual[0]):
                    kind = "+Inf" if actual[0] > 0 else "-Inf"
                observations.append(kind)
            results.append(
                dict(capacity=capacity, b_mM=b, expected=expected.tolist(), net_class=observations)
            )
    return results


def measured(rows):
    out = []
    for s in rows:
        q = (s["v_forward"] * s["km_reverse_mM"]) / (s["v_reverse"] * s["km_forward_mM"])
        _, _, _, state, p = host(
            ("A", "B"),
            [1, s["assayed_quotient"]],
            [
                route(
                    "pgi", {"A": 1}, {"B": 1}, km={"A": s["km_forward_mM"], "B": s["km_reverse_mM"]}
                )
            ],
            [0, -np.log(q)],
        )
        n = sr.node_amounts(state, p, xp=np)
        evaluate = native_rates(p)[1]
        rate, _, _, aff = evaluate(n, np.ones(1))
        assert rate[0] > 0 and np.isclose(float(aff[0]), np.log(q / s["assayed_quotient"]))
        n[1, 0] = q
        at_root, _, _, root_affinity = evaluate(n, np.ones(1))
        np.testing.assert_allclose([at_root[0], root_affinity[0]], 0, atol=1e-14)
        out.append(
            dict(
                study=s["id"],
                kinetic_Haldane=q,
                separately_assayed=s["assayed_quotient"],
                affinity_at_assayed_ratio_RT=float(aff[0]),
            )
        )
    return out


def equilibrium_range():
    # This unscaled one-share route has finite net and one-way fluxes even in float64.
    # Both initial pools are 100 fmol. The physical stage is inside both step limits.
    _, _, op, state, p = host(
        ("A", "B"), [100, 100], [route("stall", {"A": 1}, {"B": 1}, rate=1e306)]
    )
    n = sr.node_amounts(state, p, xp=np)
    h = 1e-307

    def evaluate(xp):
        net = sr._extended_network(p, xp.ones(1), xp=xp)
        rates, gross = sr._extended_route_rates(n, net, p, xp=xp)
        _, ok, hl, hrho, _ = sr._extended_stage_rates(n, net, p, h, xp=xp)
        return rates.rate, gross[0], gross[1], ok, hl, hrho

    result = {}
    for label, fun in (
        ("numpy", lambda: evaluate(np)),
        ("jax_cpu", jax.jit(lambda: evaluate(jnp))),
    ):
        with np.errstate(invalid="ignore", over="ignore"):
            rate, f, r, ok, hl, hrho = map(np.asarray, fun())
        assert rate[0] == 0 and np.isclose(f[0] / 1e308, 1) and np.isclose(r[0] / 1e308, 1)
        np.testing.assert_allclose(hl, 0.1, rtol=5e-13)
        if np.isfinite(hrho):
            np.testing.assert_allclose(hrho, 0.2, rtol=5e-13)
        result[label] = dict(
            accepted=bool(ok),
            h_loss=float(hl),
            h_rho=float(hrho) if np.isfinite(hrho) else "nonfinite",
        )
    with np.errstate(invalid="ignore", over="ignore"):
        after, ok = step(op, state, p, np.ones(1), h)
    assert np.array_equal(after.amount_increment, state.amount_increment)
    return dict(exact_h_rho=0.2, host_accepted=bool(ok), backends=result)


if __name__ == "__main__":
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    data = json.loads(DATA.read_text())
    with localcontext() as ctx:
        ctx.prec = 80
        results = dict(
            ordinary=ordinary(data),
            spectral=spectra(),
            mixed=mixed(data["mixed_node"]),
            range_probe=extreme(data["range_probe"]),
            equilibrium_range=equilibrium_range(),
            pgi=measured(data["pgi"]),
        )
    print(json.dumps(results, indent=2, allow_nan=False))
