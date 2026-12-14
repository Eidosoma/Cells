"""Infer five independent stall quotients from Cells rates, then test two cycles."""

import json
import math
from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.specs import parse_spec
from cells.operators import species_reactions as sr
from cells.registry.models import get_model
from validation.tissue import species_reactions_fixtures as fx

NAMES = ("A", "B", "C", "D")
# A ⇌ B, 2B ⇌ C, 2A ⇌ C, C ⇌ D, A + B ⇌ D.
# Rows here are routes, columns species. Negative turns reverse a route.
NU = np.array([[-1, 1, 0, 0], [0, -2, 1, 0], [-2, 0, 1, 0], [0, 0, -1, 1], [-1, -1, 0, 1]])
TURNS = np.array([[2, 1, -1, 0, 0], [-1, 0, 1, 1, -1]])
EPS = np.finfo(float).eps


def layout(c0, mu, rates):
    species = [
        fx.species(s, moieties={"m": w}, mu=potential)
        for s, w, potential in zip(NAMES, (1, 1, 2, 2), mu, strict=True)
    ]
    routes = []
    for i, (nu, rate) in enumerate(zip(NU, rates, strict=True)):
        left = {s: int(-x) for s, x in zip(NAMES, nu, strict=True) if x < 0}
        right = {s: int(x) for s, x in zip(NAMES, nu, strict=True) if x > 0}
        routes.append(fx.passive(f"r{i}", {"cells": ["cell_0"]}, left, right, rate))
    raw = fx.species_world(NAMES, faces=False, dt=0.001, end=0.004)
    raw["model"]["cells"][0]["initial_amount_fmol"].update(dict.fromkeys(NAMES, 1.0))
    spec = parse_spec(
        fx.with_reactions(raw, species, routes, fx.always([r["id"] for r in routes]), c0=c0)
    )
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    assert [spec.model.species_ids[i] for i in p.reaction_rows] == list(NAMES)
    assert np.all(np.asarray(p.reaction_route_node) == 0)
    assert np.all(np.asarray(p.reaction_route_law) == sr.PASSIVE)
    return p, sr.node_amounts(state, p, xp=np)


def evaluate(n, p, xp):
    net = sr.network(p, xp.ones_like(p.reaction_rate_constant), xp=xp)
    rates = sr.route_rates(n, net, p, xp=xp)
    return rates.rate, rates.affinity


compiled = jax.jit(jax.vmap(lambda n, p: evaluate(n, p, jnp), in_axes=(0, None)))


def solve(p, amounts, c0, backend):
    # Each row of the batch probes just one route. Only its product activity
    # is varied. No shared equilibrium state or thermodynamic input enters
    # bisection. The other four rates in that row do not set its root.
    idx = np.arange(len(NU))
    target = np.argmax(NU, axis=1)
    assert np.array_equal(NU[idx, target], np.ones(len(idx)))
    activities = np.array([0.75, 1.25, 1.5, 0.875])
    reactants = np.prod(activities ** np.maximum(-NU, 0), axis=1)
    scale = float(p.volume[0]) * c0
    probes = np.repeat(amounts[None, :, :], len(idx), axis=0)
    probes[:, :, 0] = scale * activities
    if backend == "jax_cpu":
        p = jax.tree.map(jnp.asarray, p)

    def read(q):
        probes[idx, target, 0] = scale * reactants * np.exp(q)
        if backend == "jax_cpu":
            values = compiled(jnp.asarray(probes), p)
        else:
            values = np.asarray([evaluate(n, p, np) for n in probes]).transpose(1, 0, 2)
        both = np.asarray(values)
        assert np.isfinite(both).all()
        return both[:, idx, idx]

    lo, hi = np.full(len(idx), -8.0), np.full(len(idx), 8.0)
    assert (read(lo) > 0).all() and (read(hi) < 0).all()
    for _ in range(56):
        q = (lo + hi) / 2
        net, _ = read(q)
        lo, hi = np.where(net > 0, q, lo), np.where(net > 0, hi, q)
    q = (lo + hi) / 2
    assert (read(q - 2**-20) > 0).all() and (read(q + 2**-20) < 0).all()
    return q, read(q)[1]


def check(c0, mu, rates):
    assert not (TURNS @ NU).any()
    assert ((abs(TURNS[0]) @ NU) != 0).any()
    p, n = layout(c0, mu, rates)
    with localcontext() as ctx:
        ctx.prec = 80
        expected = np.array(
            [
                float(-sum(int(k) * Decimal.from_float(a) for k, a in zip(col, mu, strict=True)))
                for col in NU
            ]
        )
    # Small fixed network, dimensionless log roots in [-8,8]. The allowances
    # are regression tolerances, not bounds on every library's logarithm.
    tol = 64 * EPS * (1 + np.abs(expected))
    product_tol = abs(TURNS) @ tol
    results = {}
    for backend in ("numpy", "jax_cpu"):
        q, aff = solve(p, n, c0, backend)
        assert (np.abs(q - expected) <= tol).all() and (np.abs(aff) <= tol).all()
        log_products = [math.fsum(q * turns) for turns in TURNS]
        assert (np.abs(log_products) <= product_tol).all()

        def products(logs):
            return np.array(
                [
                    math.prod(math.exp(x) ** int(k) for x, k in zip(logs, turns, strict=True))
                    for turns in TURNS
                ]
            )

        ratios = products(q)
        assert (np.abs(ratios - 1) <= product_tol).all()
        # Corrupt just the first reported log quotient after extraction.
        planted = q.copy()
        planted[0] -= 1 / 16
        offset = products(planted)
        assert (np.abs(offset - 1) > product_tol).all()
        np.testing.assert_allclose(offset, np.exp(-TURNS[:, 0] / 16), rtol=0, atol=max(product_tol))
        results[backend] = dict(
            quotients=np.exp(q).tolist(),
            max_log_error=float(max(abs(q - expected))),
            max_abs_affinity_RT=float(max(abs(aff))),
            log_products=log_products,
            products=ratios.tolist(),
            offset_products=offset.tolist(),
        )
    return dict(
        standard_mM=c0,
        mu_RT=mu,
        forward_per_s=rates,
        absolute_product_tolerance=product_tol.tolist(),
        results=results,
    )


if __name__ == "__main__":
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    potentials = (-0.6, 0.35, -1.15, 0.78)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        rows = [
            check(0.125, potentials, (1.0, 2.0, 3.0, 4.0, 5.0)),
            check(4.0, potentials, (4.0, 0.25, 2.0, 0.5, 3.0)),
            check(1.0, (0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0, 1.0)),
        ]
    print(
        json.dumps(
            dict(routes=NU.tolist(), traversals=TURNS.tolist(), cases=rows),
            indent=2,
            allow_nan=False,
        )
    )
